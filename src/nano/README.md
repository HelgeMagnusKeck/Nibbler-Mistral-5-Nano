# src/nano - the Mistral 5 Nano engine

The loader (`weights.h`), the forward pass (`forward.h`), generation for the tools (`generate.h`) and the server's
engine (`engine.h`, `fp4::Engine`). Linears are kern/prod's, the GDP core is kern/gdp's, attention and the lightning
indexer are kern/dsa's. Tests: `tests/nano` (`nano_golden`, `nano_engine_test`, `nano_long`, `nano_load_check`,
`nano_slots`, `nano_copy_test`).

## The merge of master 0.4.7 (2026-12-20)

Branch pr-nano-m047 merges Nibbler master 6ae6bc8 (server 0.4.7) into pr-nano-1 (27bc88a). What the Nano server took
(src/server README "Master's server 0.4.7"): `cache_prompt` false (engine.cpp `Job::cache`: no match, no snapshots,
nothing kept in the slot), `/metrics` `engine.cache` from the slots' cache (engine.cpp `cstats_` and `publish()`; no
host tier, so its three counters stay 0), `/health` `"memory"` (`gpu::held`: the arena and the pinned memory), the
start's times. Not taken: `--prompt-slice-ms` (accepted and ignored: the engine runs a whole chunk or `--prompt-budget`
rows per round, no layer slices) and master's memory plan changes (src/engine's `--plan`; Nano fits its context at
start).

**Linux pinning.** Master pins the arena's mapped memory on Linux with `cudaHostRegister` (faster for its 20 GiB of
tables); under WSL the device address then differs from the host's. Forward's two small mapped tables (ids, rows,
positions ..., the head screen's margins) used the host pointer in kernels too: `nano_engine_test` in WSL failed with an
illegal address (with `NIBBLER_PIN_MODE=alloc` it passed). Those two now come from `cudaHostAlloc` on Linux
(`Forward::pinned`, one address on both sides); Windows keeps the arena, its code unchanged. The loader already kept
host and device pointers apart.

**Stack limit (kern/dsa, issue #4's finding).** `NIBBLER_GRAPH_MEM=1` makes the engine print a line whenever the
driver's stack limit or the free GPU memory changes by 16 MiB or more. Before: in the first round (a 74-token request)
the limit went from 1,024 to 13,408 bytes and 914 MiB of the share went with it; the dsa score kernels' bulk copies
called `__cuda_syscall_cp_async_bulk_unicast` (`.shared::cluster` destination; no other Nano kernel calls a driver
routine: `cuobjdump -elf` on every kern and nano library, Windows and Linux). After (`.shared::cta`): the limit stays
1,024 through short requests, 8K reads and decoding past 2,048 positions. Measured with start-nano.ps1 -Best, A B B A in
one session (A before, B after; tok/s; 8K = a 9,744-token read with cache_prompt false, second read):

| | nvidia-smi used after the runs | short decode (1,024 tokens, greedy) | 8K read | decode after the 8K prompt |
|---|---|---|---|---|
| A | 64,077 / 64,103 MiB | 104.9 / 102.7 | 4,819 / 3,744 | 100.3 / 94.4 |
| B | 63,170 / 63,192 MiB | 105.3 / 104.8 | 4,912 / 4,991 | 100.7 / 99.4 |

907-911 MiB freed; A used up to 64,103 of the share's 65,536 MiB (the stack took most of the 1 GiB the context fit keeps
free). The speeds are the same within the drift; the last A run read slower in both reads (4,184 first read), likely
heat after three back-to-back runs, so no speed gain is claimed. Bits: `nano_long --n 8192 --trunk8 1` streams digest
27a0274971d0140f (Windows and Linux), `nano_golden --trunk8 1 --head8 1 --mtp 1 --mtp-hot 32768 --timed 24`
b25dc85aa103ae58 (streams and logits 7f323aff548fb947), every `nano_slots` digest, `kern_dsa_tests` 94 checks: the same
before and after.

Checked on the merged branch (Windows): server_tests 3,641 checks, engine_memplan_tests 132, `nano_engine_test` (also
`--mtp 1 --mtp-hot 32768 --copy 16`), `nano_cache_test` (also `--mtp 1`), `nano_golden` and `nano_slots` as above
PASS; start-nano.ps1 -Best starts (8 slots, context 131,072, arena 60.70 GiB) and wrote a C++ request at 106.8 and
109.5 tok/s (sampled, 1,386 and 1,448 tokens). Linux (WSL): all targets build; server_tests, engine_memplan_tests,
`nano_engine_test` and `nano_long` PASS.

## Linux and the merge of master 0.4.5 (2026-12-19)

Branch pr-nano-linux merges Nibbler master 9705cdf (server 0.4.5: the Linux port for the DGX Spark, prompt_hc2,
--plan, --tables-gpu, --snapshots, the model folder) into this fork (0012393). The Nano parts build with `build.sh` in
WSL (GCC 14, `wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/<work tree>/build.sh <name> all`) under master's convention:
the file reads of config.cpp, weights.cpp and nano_load_check are `#ifdef _MSC_VER` (`_wfopen`, `_fseeki64`) /
`#else` (`std::fopen`, `fseeko`) pairs, the default checkpoint and golden-dump folders of the tools and tests are
`#ifdef _WIN32` pairs (Linux: `/mnt/d/Models/Mistral-5-Nano-95B-A7B-Preview`, `/mnt/c/Users/<user>/fp4-ref/nano-golden/
capital-fr`, WSL's view of the same folders); the server took master's Linux side (signals, `nibbler`).
`tools/nano/start-nano.sh` / `stop-nano.sh` are small Linux twins of the PowerShell scripts (nibbler's options passed
through as they are; tested with `--fake`).

Checked 2026-12-19 with a 32 GB GPU share (the whole model does not fit, so slices only), Windows and Linux alike:
the CPU tests (json, net, text, chat, media, server, engine_memplan; Linux also engine_sha256) pass;
`nano_golden --blocks 0:10` and `28:40` (BF16, and trunk8 + head8) PASS on Windows, `--blocks 0:6` and `34:40 --trunk8 1
--head8 1` PASS on Linux with the same numbers as Windows; `nano_engine_test` (also `--mtp 1 --mtp-hot 32768` on
Windows), `nano_cache_test`, `nano_long` and `nano_load_check --blocks 10` PASS on both. In WSL the load reads the
checkpoint through /mnt/d at about a tenth of the Windows speed (load_check 70 s against 6 s).

Not run yet (they need the whole model, a 64 GB share): `nano_load_check`, `nano_golden --trunk8 1 --head8 1
--timed 30` (and `--mtp 1 --mtp-hot 32768 --timed 24`), `nano_run --ids
<ref>\nano-golden\capital-fr\ids.json --n 40`, `nano_slots`, and the server's sampled speed check
(start-nano.ps1 with the f4a29df options above, then the app's tests); on Linux none of them (30 GB of WSL RAM).

Master's features Nano does not get: `--plan` (no memory plan for Nano: it answers `{"ok": false, ...}`; the engine
fits its context to the free GPU memory at start), `--tables-gpu` and `--prompt-hc2` (Qwen's tables and
hyper-connections; accepted and ignored with the note line), `--snapshots N|auto` in Qwen's sense (Nano keeps its own
per-slot count; `auto` keeps its default 2), vision on Linux (the fork serves text only), the installers' Nano side:
`installer/` and `installer/linux/` (with master's model folder setting) still install the Qwen server; the fork has
not changed them.

## Speed in the Nibbler app (the user's benchmark runs)

The app sends no temperature, so every writing test is sampled (Mistral's defaults, T 1, min_p 0.005). tok/s as the
app shows them; "at once" is the total over all requests.

| run | writing code, mean of 15 | prose, mean of 6 | reading 4K / 8K / 16K / 32K / 64K | 1 / 2 / 4 / 8 at once |
|---|---|---|---|---|
| 324cab9, 4 slots: trunk8 head8, prompt_a8, mtp 1 | 62.5 (57-78) | - | avg 4,061 (3,867-4,324) | 57 / 86 / 123 / 122 |
| 2d116bd, 4 slots: + head screen, trunk4 gdp,dsa calibrated, prompt_moe4 | new code 73.5-74.1, rewrite 75.1-81.0, edit 74.3-79.6 | - | - | - |
| f4a29df, 8 slots: + prompt_t4x2, decode experts grouped | 78.1 (73.9-85.4) | 68.1 (56.8-79.4) | 4,493 / 4,829 / 4,819 / 4,836 / 4,512 | 78 / 126 / 189 / 264 |
| 5b27170, 8 slots: + moe_sparse, trunk4 gdp,dsa,dense,shared (2026-12-20) | 128.2 (new 89-95, rewrite 198-285, edit 111-158) | 126.1 | 4.7-5.1K (128K 3,850) | 91 / 153 / 225 / 305 |
| 8d43e1c, `start-nano.ps1 -Best` (+ A4 w2, wide A4 w1, PDL and graph branches; 2026-12-20) | 134.0 (new 98.5-103.6, rewrite 203.7-292.1, edit 121.8-174.9, tests 90.8-98.4, think 86.3-96.5) | 116.6 (87.0-120.4, rewrite 204.9) | 4,479 / 5,659 / 5,607 / 5,482 / 5,268, 128K 4,755 | 100 / 165 / 238 / 333 (16: 325) |
| 8da3034, `start-nano.ps1 -Best` (+ levers 12, 13, 14, 29, 30, 32, 35: MTP in 4 bits, hot ids from the model's output, prediction field, codes from the producers, reserve 512 MiB, 3 snapshots + stride, L2 prefetch and sparse spread; context 143,360; 2026-12-20) | 138.1 (new 99.5-106.8, rewrite 209.8-290.2, edit 128.0-180.2, tests 99.7-100.4, think 94.1-98.2) | 119.0 (88.5-122.3, rewrite 206.1) | 5,029 / 5,587 / 5,310 / 5,132 / 5,030, 128K 4,501 | 101 / 164 / 246 / 328 |

The f4a29df run in detail (2026-12-18, server
`start-nano.ps1 -Slots 8 -Trunk8 -Head8 -HeadScreen -Trunk4 -Trunk4Groups gdp,dsa -Trunk4File <side file> -PromptA8
-PromptA8Form 2 -PromptMoe4 -PromptT4x2 -Mtp 1 -MtpHot 32768`; context 77,824 per slot):

- Writing code, tok/s (drafts taken): new code C++ 75.4 (64 %), C# 78.2 (63 %), JS 78.0 (63 %); rewrite file 85.4
  (95 %), 81.7 (79 %), 84.4 (78 %); code edit 78.6 (75 %), 83.8 (78 %), 74.4 (67 %); write tests 75.7 (61 %), 74.8
  (63 %), 74.5 (68 %); think then code 77.3 (66 %), 75.2 (63 %), 73.9 (62 %). Peak 103.
- Prose: story 56.8 (44 %), essay 66.0 (61 %), explain 66.8 (62 %), letter 72.6 (55 %), rewrite 79.4 (77 %),
  translate 66.7 (55 %).
- Reading 128K: refused (the prompt does not fit 77,824 tokens, the context per slot with 8 slots).
- At once, tok/s each: 78.1 / 63.6 / 47.7 / 33.5. Each run of 2, 4 and 8 at once dips to 30-70 tok/s in all for
  about 2 s about two thirds of the way through: the thinking budget's second pass re-reading the whole conversation,
  fixed 2026-12-19 (see "The dips with several requests at once" below).

The 8d43e1c run (the user's, 2026-12-20, one session): against 5b27170 new code +9 % (C++ / C# / JS 98.5 / 102.0 /
103.6 tok/s, drafts taken 59 %), the mean of the 15 +4.5 %, reading +10-24 % (128K 3,850 -> 4,755), at once +6-10 % (a second run with the app set to 16 at once: 1 / 2 / 4 /
8 / 16 at once 100 / 165 / 238 / 333 / 325 tok/s, 101.1 / 83.4 / 60.2 / 42.3 / 41.1 each; 16 is no faster than 8,
the server's 8 slots).
Prose fell 126.1 -> 116.6 (story 87.0, essay 94.7, explain 94.5, letter 120.4, rewrite 204.9, translate 98.2; drafts
taken 40-76 %): sampled at T 1 and within the ~10 % between sessions; nothing on the branch changes output bits.

Public yardsticks on the same GPU class (DGX Spark, their own numbers, not measured here): a vLLM recipe with a mixed
NVFP4/FP8 trunk about 60 tok/s for 1 user and 139 for 4; ZackO2o's chonkengine reads 5,190-5,330 tok/s at 8K-64K.

## What could still make it faster (2026-12-18, most expected gain first)

**Replaced on 2026-12-20 by [LEVERS.md](LEVERS.md), the todo list of every known lever.** The list below is kept as
history.

1. **Copy drafts: done as option `copy`** (2026-12-19, see "Copy drafts" below; rewrites 85 -> 201 tok/s with
   `--copy 16`, 223 with 32); widths by a cost model since pr-nano-fast (+2-4 %). Left: copy rounds through the prompt
   path when long, and the OpenAI `prediction` field as a copy source.
2. **128K context with 8 slots.** The caches are fixed per slot (10,404 bytes per token x 8). One pool shared by
   all slots (a long request takes what short ones leave), or FP8 K|V (512 instead of 1,024 bytes per layer and token).
3. ~~The 2-second dips with several requests at once.~~ Done 2026-12-19: not graph captures but the thinking
   budget's second pass (see "The dips with several requests at once"). What is left of short stalls: a joining
   request's prompt chunk (about 50 rows: a 105-115 ms round instead of 25-47) runs between decode steps; short
   chunks in decode form (grouped experts), or split across rounds, would smooth that. A request with a long prompt
   joining while others write is a stall of its own, not seen in the app's test: one 4,096-row chunk per round
   (about 0.9 s) leaves the writers one step per chunk. A per-round budget for prompt rows while any slot writes is
   built as option `prompt_budget` (pr-nano-fast, default off); still to measure for the writers and the joiner's time
   to first token (e.g. 1,024 rows).
4. **Drafts at many slots.** With the grouped experts an extra verify row costs less than when `--mtp-auto` was
   measured (pr-nano-draft 4fae1f2, parked: it tied mtp 1, and at 8 slots no drafts beat mtp 1 by 0-10 %). Measure
   again on this branch: mtp 0/1/2 by slot count, then `--mtp-auto`. The hot id set (32,768) costs 4.5-5 points of
   first-draft acceptance on code and prose: a larger set, or one ranked by the model's own output.
5. **The rest of the trunk in 4 bits** (measured 2026-12-20, see "Which groups in 4 bits": take
   `--trunk4 gdp,dsa,dense,shared`; latent stays int8). Earlier note: (dense, shared, latent, mtp; still int8). All groups: 15.8 ms a step against
   17.5-18.1, but greedy text left the reference at token 7 (near-ties). Judge it by KL divergence against the 8-bit
   model rather than by 40 greedy tokens; a published INT4 recipe keeps those layers at 4 bits without losing GSM8K.
6. **Reading.** The int8 trunk products left (CUTLASS MXFP8 measured 1.44-1.83x in lab/cutlass) or `prompt_t4x2` for
   them once (5) lands; FP8 DSA prompt attention; 4K reads slower than 8K (one short chunk's fixed costs); 64K
   loses 7 % to the indexer, which grows with the context.
7. **Smaller:** GDP lazy commit (fewer state writes per round, the Qwen engine's design); prompt-a8 codes written by
   the producing kernel; prompt sub-graphs interleaved with decode steps.
8. **The user's call:** speculative sampling (draft probabilities against the model's) would take more sampled drafts
   but give up the promise that drafts never change a token.

## FP8 K|V caches (option `kv8`, default off, 2026-12-19)

`--kv8` (start-nano.ps1 `-Kv8`, ForwardOptions / EngineOptions `kv8`) stores K|V of every attention layer, the MTP
head's too, in the model's trained form (params.json `dsa.fp8_kv_cache`, kern/dsa `KvFmt::fp8`): 528 instead of 1,024
bytes per layer and token, so the caches take 5,940 instead of 10,404 bytes per token and slot, and the context fit
uses that. Measured (the user's 8-slot settings with prompt_a8 2, prompt_moe4, prompt_t4x2, mtp 1, A B B A in one
session): context per slot 86,016 -> 131,072 (the default request; the most that fits not measured, about 150K by the
sizes); C++ / C# new code 80.0 / 81.5, 79.7 / 77.0 tok/s without, 78.0 / 76.3, 79.3 / 80.6 with (within the drift);
64K read (second run of each pair) 4,572 / 4,542-4,617 without, 4,588 / 4,727 with. KL against the BF16 engine
(tests/nano/kl.cpp, 1,473 positions): kv8 alone 0.00118 (top-1 98.4 %); the user's settings 0.00624 (96.8 %), with
kv8 0.00629 (96.6 %).

## Copy drafts (option `copy`, default off, 2026-12-19)

Rewrites and edits repeat long spans of the prompt, but MTP 1 drafts one token per round, so the app's rewrite tests
wrote at 82-85 tok/s. With `--copy N` a slot whose output continues a span it has seen proposes up to N drafts copied
from that span. They are verified in one step and the longest matching prefix is kept; otherwise the slot takes its
ordinary MTP round.

**Finding the span** (engine.cpp `CopyIndex`, one per slot). Every token of the prompt and of the output goes into an
index keyed by the last 3 ids, with the newest position first and a chain to older ones. A lookup tries up to 256
candidates, newest first, and takes the one with the longest backward match (up to 64 tokens). Drafts are the tokens
after it; where the source runs into the end of the history they continue periodically, which covers repeated lines.

**When a slot copies** (engine.cpp `copy_propose`, `choose_widths`). A proposal takes up to N drafts, limited by the
context left and by max_tokens; it must be longer than the MTP draft, and its first token must equal the MTP head's
own first draft. If not, the slot takes its MTP round. That gate is what keeps copy windows out of new code and prose,
where a 3-gram match is often wrong: the head, which already sees the context, has to agree before extra rows are
paid for.

The width (a power of two, at least 2) is chosen by cost since pr-nano-fast (2026-12-19). Each slot keeps its copy
acceptance per draft (drafts kept against windows refused, earlier rounds fading by 0.8 per copy round; start 4 : 1)
and its MTP acceptance (a running average). A window of d drafts is expected to give 1 + p + p^2 + .. + p^d tokens.
The engine keeps the round time (draft + step + choices) by the step's total rows, as measured (an average that follows
drift; rows not measured yet interpolated, beyond the measured ones +1 ms per row). Every slot starts with its MTP
window; then, slot by slot, the width (or MTP) that gives the whole round the most expected tokens per ms wins. So an
extra row is paid for only where it earns more than the round's tokens per ms: with 8 slots writing a long window costs
the others their round time too. `NIBBLER_NANO_COPY_RULE=double` gives the earlier rule (start at 4 drafts, double
while a window is kept whole, back to 4 on a refusal), to compare.

The acceptance is kept for all slots together by the proposal's match length (< 8, < 16, < 32, < 64, 64 tokens).
A first try kept it per slot: after a few refused windows (the part of a file an edit changes) p fell, the slot never
copied again, and p never recovered (C++ edit 106 -> 86 tok/s). The match length is known every round, copy or not:
past an edit it grows again as the output repeats its source, and the longer buckets carry the high acceptance.

Measured (ab.py, 8 slots, the best settings with copy 32, one binary, A = `NIBBLER_NANO_COPY_RULE=double`, B = cost;
A B B A in one session, tok/s, mean of the two runs per side; every test wrote the same number of tokens in all four
runs):

| | new code (3) | rewrite (3) | edit (3) | 4 at once |
|---|---|---|---|---|
| doubling | 77.8 / 79.8 / 76.5, mean 78.0 | 314.6 / 168.8 / 175.7, mean 219.7 | 107.2 / 148.8 / 98.8, mean 118.2 | 192.0 |
| cost | 81.1 / 80.5 / 80.4, mean 80.7 (+3.4 %) | 302.6 / 175.4 / 195.8, mean 224.6 (+2.2 %) | 109.4 / 155.9 / 101.5, mean 122.3 (+3.4 %) | 200.4 (+4.4 %) |

**One step, windows per slot** (forward.h `step(slots, ids, windows)`). Each slot brings its own window length
(1, MTP's 1+d, or 1+D copy drafts); graphs are captured per (rows, slots, windowed, wide, screened). The MTP pending
rows and the candidate rows are sized `wmax = max(mtp, copy) + 1` per slot (`sample_dev.h` kCandMaxRows 288; the engine
caps copy so slots x wmax fits).

**GDP state rollback without more banks.** The GDP state banks stay `mtp + 1` per slot. Window rows past the banks
store no state. Instead, in a step with copy windows ("wide"), each GDP layer's fused input rows are rounded to BF16 into
`gsave_` (32 layers x rows x 37 KB), the same values the window kernel reads. When a slot keeps more rows than it has
banks, `accept` replays those rows with `gdp::prompt` onto the state the last banked row stored. That kernel gives the
same bits as the window and decode kernels, so the state is exactly what plain decoding would have left. DSA and the
attention caches need no rollback: positions past the kept prefix are overwritten by the next step, as with MTP. The
conversation cache sees only kept tokens. With ThinkControl, a slot that has ids of the engine's own to feed
(wrap-up, close) feeds them as its MTP drafts and runs no copy window that round; its copy index takes every
delivered token, the engine's own included.

**Exactness.** Acceptance is MTP's: each draft is compared with the token sampled exactly as without drafts, so the
tokens never change, greedy or sampled. Checked:
- `nano_engine_test --copy 8` and `--copy 16 --mtp 1 --mtp-hot 32768` PASS. Section 9 runs three requests at once
  (greedy and sampled, 40 tokens) with an oracle copy source (`Engine::test_copy`, the reference tokens with every
  11th wrong): tokens equal, 18 copy windows per request, 30 of 45 drafts kept. `--copy 8 --mtp 2 --blocks 4`: every
  copy check passes; the one failure is the auto-fit check that already fails without copy at 4 blocks.
- `nano_copy_test` (whole model, best settings): `src/nano/head_screen.cu` (5,601 tokens) returned with one word
  renamed, 800 tokens. Greedy digest 92425ce38fbeb462 and sampled (T 1, min_p 0.005, seed 42) 84c445aa98e15e84 are the
  same with `--copy 16` as with `--copy 0`. Speed 74.7 -> 127.8 tok/s greedy, 78.4 -> 156.1 sampled. Copy rounds take
  39-43 ms and keep about 10-11 drafts; other rounds take 20-24 ms. The test opens one engine per process (`--save` /
  `--ref`) because of the second-engine issue below.
- No regressions: `nano_cache_test` (also `--mtp 1`), `nano_long`, and `nano_golden --trunk8 1 --head8 1 --mtp 1
  --mtp-hot 32768 --timed 24` PASS. Linux (WSL, build.sh) builds all 265 targets.

**Speed in the app's tests** (tools/appbench.py by script, sampled, port 8092, 8 slots, the best settings: trunk8,
head8, head screen, trunk4 gdp+dsa calibrated, prompt-a8 form 2, prompt-moe4, prompt-t4x2, mtp 1, mtp-hot 32768;
A B B A in one session, tok/s per test, mean of the two runs per side):

| | new code (3) | rewrite (3) | edit (3) | 4 at once |
|---|---|---|---|---|
| copy 0 | 78.1 / 77.6 / 75.9, mean 77.2 | 89.2 / 81.3 / 84.4, mean 85.0 | 84.4 / 86.1 / 79.5, mean 83.3 | 182.4 |
| copy 16 | 73.2 / 76.7 / 78.5, mean 76.1 | 269.6 / 161.5 / 173.0, mean 201.4 | 108.9 / 143.3 / 96.2, mean 116.1 | 181.6 |

Rewrites 2.37x, edits +39 %, new code -1.4 % (within the run-to-run spread; the first A run overlapped a WSL build),
4 at once the same. In new code, copy rounds still pay per ms: 2.8 tokens in 31 ms against MTP's 1.56 in 21.7 ms.
Kept-draft counts are equal between the two runs of each side, consistent with identical tokens. Prose was not
measured.

A second A B B A, copy 16 against copy 32 (rewrite and edit only): rewrite 196.7 -> 223.0 (+13 %), edit 113.9 -> 119.5
(+5 %).

**Memory.** `gsave_` and the logits and screen rows grow with slots x wmax: context per slot at 8 slots is 86,016
tokens without copy, 81,920 with `--copy 16` and 77,824 with `--copy 32`.

**Found on the way, not fixed:** a second Nano engine with MTP opened in the same process gets head drafts that are
never accepted (tokens still right). Whichever engine opens second shows it, with or without copy. Zeroing the freed
GPU memory did not help. One engine per process (the server) is not affected.

**Left:** long copy windows through the prompt path. (The request's `prediction` field as a copy source: done, next
section.)

## Prediction field as a copy source (lever 14, pr-nano-l14, 2026-12-20)

OpenAI's chat completions take `"prediction": {"type": "content", "content": "<text>"}` (or a list of text parts):
text the client expects the answer to repeat largely, such as the edited file. The server tokenizes it as plain text
and hands it over as `RequestSpec::prediction`. With `--copy`, the engine pushes those tokens into the slot's copy
index right after the prompt (engine.cpp `start_slot`). The written tokens follow, so the copy lookup finds it like
any earlier text. Without `--copy` it is dropped at submit, and it never reaches the history, the penalties or the
conversation cache. Drafts from it are checked like every copy draft, so the tokens are the same with or without it.

**Why after the prompt and not before it.** The lookup tries the 256 newest places that end in the same 3 tokens. In
a long agent prompt, common code 3-grams (indentation, `}\n`, `);\n`) repeat hundreds of times, so a source placed
before the prompt would often never be reached. After the prompt it is the newest text except for what has been
written. The 3-grams across its two ends are junk: at most a refused window or two.

**Counts.** A copy window remembers whether its source started inside the prediction (`Slot::copy_pred`). Its kept
drafts add up to `Finish::prediction_accepted`. The server reports that number, capped at the prediction's length,
as `usage.completion_tokens_details.accepted_prediction_tokens`, and the rest of the prediction as
`rejected_prediction_tokens`. Both appear only when a prediction was sent. They are this engine's counts: prediction
tokens used as kept drafts. The token the model chooses at the end of a window is not counted, even when it equals the
prediction. OpenAI defines its counts by its own matching.

**Measured** (one session, build l14, the -Best settings through gpu.ps1: 8 slots, trunk8, head8 + screen, trunk4
gdp,dsa,dense,shared calibrated, prompt options, mtp 1 over 32,768 ids, copy 32, kv8, moe_sparse, context fitted to
151,552). One request at a time, `cache_prompt` false. `src/nano/head_screen.cu` (342 lines) is returned with `seeds`
renamed to `probes`, reasoning_effort none, and the prediction is the renamed file in a ```cpp block (5,619 tokens).
Each case ran A B A B; tok/s is the engine's `predicted_per_second`, as the mean of the two runs with the runs in
brackets. Script: a scratch predbench.py, not kept.

| case | sampling | without prediction | with prediction | drafts kept (without / with) | accepted / rejected prediction tokens |
|---|---|---|---|---|---|
| file in the prompt with line numbers (`cat -n`, as agents' read tools show it) | greedy | 188.4 (189.3 / 187.5) | 349.7 (341.6 / 357.8), +86 % | 4,861 of 8,602 / 5,628 of 6,037 | 5,442 / 177 |
| same | sampled (T 1, min_p 0.005, seed 42) | 184.0 (182.4 / 185.6) | 345.5 (343.0 / 348.0), +88 % | 4,830 of 8,483 / 5,599 of 5,953 | 5,443 / 176 |
| the file in the prompt as is | greedy | 353.0 (365.1 / 340.8) | 349.2 (361.3 / 337.0), -1 % (run-to-run spread) | 5,580 of 6,216 / 5,626 of 6,110 | 5,448 / 171 |
| same | sampled | 268.0 (266.2 / 269.7) | 285.8 (280.7 / 290.9), +7 % | 5,695 of 6,453 / 5,780 of 6,356 | 5,368 / 251 |

All four cases wrote the same text with and without the prediction, in both runs of each (6,083 / 6,045 / 6,064 / 6,557
tokens). When the prompt shows the file only with line numbers, its copy source breaks at every line: each line costs
a refused window and a new match. The clean prediction gets the edit close to the speed of a plain rewrite. When the
prompt already holds the file as is, the prediction gives about the same speed. With sampling it does a little better,
since a sampled token that leaves the prompt's text can still match the edited text in the prediction.

A prompt with no copy of the file at all was not measured as a speed case: the model cannot write a file it has never
seen, so its answer does not follow the prediction. In OpenAI's own use the file is in the prompt and the prediction
is the expected result. That is the "as is" row.

Exactness: `nano_engine_test --copy 16 --mtp 1 --mtp-hot 32768 --moe-sparse 1 --prompt-moe4 1` PASS. `nano_long --n
8192 --trunk8 1` PASS with streams digest 27a0274971d0140f. server_tests: 3,655 checks, 0 failed, including the new
`prediction` section.

## Prompt chunks of 8,192 rows (pr-nano-fast, 2026-12-19)

`prompt_chunk` was clamped to 4,096; it now takes up to 16,384, and its default 0 picks 8,192 where the context asked
for still fits. Nothing else had to change: every kernel of the prompt path takes any row count, and a row's bits do
not depend on where the chunks are cut.

Measured (ab.py reads, 8 slots, the best settings with copy 32, A B B A in one session, tok/s):

| chunk | 16K (14,275 tokens) | 64K (56,878 tokens) | context per slot (8 slots) |
|---|---|---|---|
| 4,096 | 4,518 / 4,884, mean 4,701 | 4,580 / 4,865, mean 4,722 | 77,824 |
| 8,192 | 5,320 / 4,934, mean 5,127 (+9.1 %) | 5,212 / 5,182, mean 5,197 (+10.1 %) | 57,344 / 61,440 |

The cost is work memory: about 285 KB per chunk row (the GDP input product f32 [rows][18,528], the expert hidden f16
[rows x 10][4,096], the expert outputs, the residual streams, ...), 1.2-1.5 GiB more at 8,192. With 8 slots that is
16-20K tokens of context per slot, so with the server's defaults (131,072 asked, fitted to memory) auto keeps 4,096;
`--prompt-chunk 8192` takes the faster reads at that context.

**Work memory shared (pr-nano-prefill2, 2026-12-20).** Per chunk row the buffers took about 361 KB (with trunk4's f16
rows); now about 213 KB, so 8,192 rows cost 1.75 instead of 2.96 GB. Buffers that are never live at the same time (one
stream, in order) share one region (forward.cpp create()): the input products (fproj_, bmid_ behind them) of a mixer or
an FFN's dense / shared half, the routed experts' hidden (a16_: only inside routed(), after the mixer's write and before
the shared half), and the MTP head's [e ; hn] rows and its x (only up to its input product / residual norm). The shared
half writes fout_ (the mixer's write has read it); the MTP head's norm outputs ma_ / mr_ are the trunk's reads xs_ / xf_
(free while the head runs); the expert outputs y are sized for the prompt's bf16 by pair (decode's f32 rows are few);
with prompt_t4x2 trunk4's f16 rows stay at 4,096 (the chunks' NVFP4 products take A4 rows; linear() runs longer inputs
in pieces). Bits unchanged (nano_long prompt against decode: same bits; nano_engine_test --copy 16 --mtp 1 --mtp-hot
32768 PASS). The user's all-tricks settings at 8 slots (kv8): context 106,496 with `--prompt-chunk 8192` before, now
the default 131,072 with auto picking 8,192 by itself (GPU arena 61.05 GiB of 62.5 free), so the 128K read runs.
The head now runs only on a prompt's last chunk (run() with logit_rows 0; about 6 ms per chunk before).

NIBBLER_NANO_PROF=<file>: an event after every checked launch of a prompt chunk (the time since the previous one goes
to its label; quantization passes inside lin() / act_lin() have their own), totals by label written to the file after
every chunk. A warm 16K read (2 chunks, 199.7 us per row, 5,006 rows/s of GPU time), share / us per row: experts (A4)
29.7 % / 59.4, GDP input product 13.3 / 26.5, attention 10.3 / 20.6 (30.4 at 64K), GDP core 9.8 / 19.5, mixer and FFN
writes 9.6 / 19.2, shared expert 7.6 / 15.2, latent down / up / combine / router / route 4.8 / 9.5, the MTP head over
the prompt rows about 3.9 / 7.8, dense FFN 3.2 / 6.4, quantization passes (int8 rows, A4 rows, sqrelu + int8) 3.5 / 7.0.
A 4K read (one chunk of 3,599 rows) takes 216 us per row: the experts 72.4 (about 70 pairs per expert fill the 32-pair
jobs worse), no fixed cost per request of note. Tried and not kept: expert jobs of 64 pairs (3 stages to fit two CTAs
per SM) were 7.9 % slower in nano_long's in-process A B B A (the kernel is bound by its mma work, not by weight reads).

## The dips with several requests at once (pr-nano-dips, 2026-12-19)

**What they were.** Not CUDA graph captures: a step log (`NIBBLER_NANO_STEPLOG=<file>`: one line per round with
its wall time, prompt chunk, slots, window, draft / step / choice times, graphs captured and their time, requests
joined and finished, tokens delivered) shows every capture costs 1-4 ms (decode step and MTP graphs alike; 6-12
captures per run, 5-13 ms in all). The dips are the **thinking budget**. The app sends 1,536 tokens without
`enable_thinking`, the model thinks, and at the budget (1,536 less the answer room of 512, less the wrap-up: about
1,003 thinking tokens) the server (src/server/generate.cpp) cancels the request and sends a second pass: prompt + the
1,024 tokens so far + the wrap-up. The engine had no ThinkControl, so the server did this for it, and the
conversation cache did not catch it: the slot had already written a token or two past the server's cut, its cached
tokens no longer prefix the new prompt, and with a 52-token prompt there is no snapshot inside it. So every request
re-read its whole conversation (1,076 rows, 300-410 ms as one chunk) at the same point, and with N requests in step
these N chunks run one per round, each round blocking every decode step: N x 0.35-0.4 s of near standstill.

Measured (the app's "at once": the same coding prompt N times, 1,536 tokens, sampled, seed 42; best settings, 8 slots,
mtp 1; one server session per row, 0.5 s windows of delivered tokens):

| at once | before: tok/s, slowest round, lowest 0.5 s window | after |
|---|---|---|
| 2 | 128.8 / 122.0, 322-374 ms, 6-20 tok/s | 126.9 / 131.0, 197-204 ms, 98-104 tok/s |
| 4 | 186.4 / 185.0, 375-392 ms, 12 tok/s | 186.8 / 202.0, 139-140 ms, 136-156 tok/s |
| 8 | 258.3 / 257.6, 410-458 ms, 22 tok/s | 272.0 / 268.8, 158-168 ms, 54-80 tok/s (the start: 8 prompts joining) |

(A B B A: before 1, after 1, after 2, before 2; "before" is the same binary with `NIBBLER_THINK_CONTROL=0`.) 8 at
once around 27-34 s, tok/s per 0.5 s: before 246 270 326 314 244 282 256 **60 44 24 24 46 22** 94, after 244 236 262 302
324 248 300 248 268 292 262 338 322 338. With mixed requests (10 prompts, caps 400-1,536, two per client in a row) the
re-reads were 240-1,076 rows at every request's two-thirds point; after, the only chunks left are new prompts
(39-52 rows; a round with 8 writing then takes 150-180 ms instead of about 53).

**The fix: ThinkControl in the engine** (engine_api.h; the Qwen engine has had it since M8). `think_control()` is true;
a request's `think` (budget, wrap, close, loop_tokens, after) is followed per slot in the engine: the reply's state as
src/chat's parser reads it ([THINK] opens the thinking, [/THINK] and [TOOL_CALLS] leave it, </s> ends the reply),
thinking tokens counted without the markers, a run of one token, and the server's rules (generate.cpp
watch_thinking): after `budget` thinking tokens the wrap-up, after `loop_tokens` equal ones `close`, </s> inside the
thinking replaced by `close` (that </s> not delivered), thinking opened again after the wrap-up closed at once. The
engine's own ids are queued and delivered in place of the rows' choices (TokenInfo empty), count against
max_tokens, and are fed as the slot's next rows: with mtp as its drafts (they always pass the check), so the wrap-up
goes in at mtp + 1 ids per round in the normal decode step, no prompt chunk, no second pass. Load time and memory:
none. `NIBBLER_THINK_CONTROL=0` (or EngineOptions::think_control false) gives the server's second pass as before.

**Identity.** nano_engine_test section 10 (also `--mtp 1 --mtp-hot 32768`): a budget of 4 with a 3-id wrap-up ended by
the engine gives exactly the tokens of the server's way (the first 4 tokens alone, then prompt + those + wrap-up),
greedy and sampled with logprobs, alone and beside a plain request (the hook `test_think_open` starts the reply inside
the thinking: a truncated model never writes [THINK]). Whole model over HTTP, 4 at once with caps 160-300 (the
budget reached in every request), trunk8 + head8 + mtp 1: control on and off give the same text, greedy 4 of 4 and
seeded 4 of 4. With the 8-bit / 4-bit prompt rows (`prompt_a8`, `prompt_moe4`, `prompt_t4x2`) on and off differ after
the wrap-up (seeded: 1 of 4 the same): the second pass read the written tokens again as prompt rows, which those
options compute differently from decode rows; with control the written tokens keep their decode-row state, as a
conversation-cache hit would. Two runs with control give the same text (4 of 4). nano_slots PASS (digests equal
across forms), nano_cache_test PASS (also `--mtp 1`).

What the server counts: with the second pass, a 1,536-token request reported 1,522 tokens (the pass's ids past the
cut are dropped); with control exactly 1,536.

## Context

`EngineOptions::max_context` (server `--ctx`, 2 .. 2^21 tokens per request; engine default 2,048, server 131,072). Up to 2,048 tokens a
row attends to every earlier position; past that, to the indexer's top 2,048 (kern/dsa). The caches are kern/dsa's,
per attention layer and token: BF16 K|V 1,024 B, indexer key 128 B + 4 B scale. With 8 attention layers that is
9,248 bytes per token per slot (10,404 with the MTP head's own layer); the engine prints it at start. When weights
(with the load's staging of quantized linears), caches, snapshots and work memory do not fit the free GPU memory less 0.5 GiB
(1 GiB until 2026-12-20, below), it takes the largest context below that fits (a multiple of 4,096, at least 8,192) and
prints one line (with the free memory and the load's staging); status().n_ctx (the server's /props and /slots) is the
context in effect. The server asks for 131,072 by default (`--ctx`), start-nano.ps1 -Best for 262,144. With
`--prompt-chunk 0` (the default) the 8,192-row chunks are kept when they fit with the context asked for or with
131,072, whichever is smaller; a larger context asked for is fitted with their work memory counted.

**The freed 0.9 GiB (lever 30, 2026-12-20).** The dsa stack fix of the 0.4.7 merge (above) gave back the 0.9 GiB the
driver's stack had taken, but -Best asked for 131,072 tokens, which fitted before and after, so nothing used it. What
the process takes beyond its arena once the fit has run, measured with -Best's arguments on port 8098 (Windows'
`\GPU Process Memory(pid_N_*)\Dedicated Usage` of the server every second, `NIBBLER_GRAPH_MEM=1`; a short request, 8
at once, a 1,716-token rewrite with copy drafts, a read of 147,141 tokens, then a read of 133,503 beside 4 writers):
145 MiB right after the load (the CUDA context, kernel code, the 1,024-byte stack limit for every thread), 211 MiB at
the most (four graph captures of 16-18 MiB in the first rounds; the stack limit stayed 1,024 B). The load's staging
(0.50 GiB at -Best) is counted in the fit but freed after the load, so it stays free as well. The reserve is now 512
MiB: it covers the 211 MiB without the staging, and with it the share kept at least 919 MiB free during the whole
run (nvidia-smi, all programs: 64,617 of 65,536 MiB at the most; the desktop and other programs held 1.3 GiB before the
start). The start line at -Best's arguments (8 slots, kv8: 5,940 bytes per token and slot):

| build, context asked for | reserve | fitted context | prompt chunk | GPU arena | caches |
|---|---|---|---|---|---|
| before, 131,072 (-Best until now) | 1 GiB | 131,072 (fits as asked) | 8,192 | 60.71 GiB | 5.80 GiB |
| before, 262,144 | 1 GiB | 155,648 | 4,096 (the long chunk did not fit 262,144, so it was dropped) | 60.98 GiB | 6.89 GiB |
| after, 262,144 (-Best now) | 0.5 GiB | 147,456 | 8,192 | 61.44 GiB | 6.53 GiB |

-Best now has 147,456 tokens per request instead of 131,072 (+16,384, +12.5 %; 8 x 147,456 = 1,179,648 tokens in all,
+131,072) and keeps the 8,192-row chunks (16K / 64K reads about 9-10 % faster than 4,096). The fit reads 62.57 GiB free
of the 64 GiB share, so the context depends on what else holds GPU memory at the start. The read of 147,141 tokens
(context 147,456) took 34.1 s (4,315 tok/s; before, at 155,648 with 4,096-row chunks, 155,328 tokens took 42.7 s,
3,638 tok/s); every request finished, `/health` "memory" stayed at device 61.44 GiB, pinned 2.35 GiB throughout.
`nano_engine_test --copy 16 --mtp 1 --mtp-hot 32768 --moe-sparse 1 --prompt-moe4 1` PASS (its auto-fit check: 1,048,576
asked for in 6 GiB gives 32,768). No speed comparison was run: no kernel changed.

## Routed experts of prompt chunks (`moe_prompt.h`, 2026-12-18)

The router's choice stays on the device: one CTA groups the chunk's (row, rank) pairs by expert (counts, scan,
column tiles of 32 pairs, a slot per pair), the latent rows are rounded once to f16, and every expert's w1 and w2
run in ONE persistent kernel of kern/prod's tiles (`tile_core.cuh`; 128 weight rows x 32 pairs per job, 2 CTAs per
SM, the experts' own K-plans 1 and 8). w1's epilogue applies weight_scale_2 and the clamped squared ReLU (`act.cuh`)
and writes h as f16 by slot; w2's jobs of a tile follow its w1 jobs a few tiles later and wait for them (h is still in
L2), and write y as bf16 by pair, the value the combine rounds y to anyway (`moe_combine16`). No host sync, no launch
per expert (before: a sync per MoE layer, two `prod_rows` launches per expert in use, the f32 hidden through a separate
activation kernel). The job layout keeps every awaited job at least two rounds of the grid back, so the waits always
end (moe_prompt.cu, `FusedT`).

Every value has the bits of `prod_rows` on that expert alone and of the decode path (`moe_decode.h`): same K-plans,
same tile sums, same epilogue. `nano_long` (prompt chunks against decode steps) still finds the same bits;
`nano_golden` on the whole model passes as before (top-1 22 of 22, the first 40 greedy tokens equal). The f32 hidden
[rows x 10][4096] is gone (671 MB at chunk 4,096), the latent rows are [rows] instead of [rows x 10].

For comparison (tests): `ForwardOptions::moe_host` keeps the old path (`nano_long --moe-host 1`, with the f32
hidden), `Forward::moe_fused = false` runs w1 and w2 as two launches (`nano_long --moe-fused 0`); same bits.

Measured (2026-12-18, `nano_long --blocks 40 --n 8192 --k 2 --chunk 4096 --trunk8 1`, prompt time of section C, one
binary, `--moe-host 1` against the default): 8,192 tokens of this repo's code (`--golden` with an ids.json of
src/nano/forward.cpp), A B B A: 2,172 / 3,476 / 3,423 / 2,142 ms, 2,356-2,393 -> 3,770-3,824 tok/s (+60 %); the
golden prompt repeated (22 distinct tokens, so few experts) 2,633 -> 2,172 ms. nsys on blocks 0..3 (one MoE layer, the
code ids, y still f32 then): the expert kernel 10.95 ms per 4,096-row chunk (40,960 pairs: about 47 TFLOPS of f16
mma work), as two launches 6.06 (w1) + 5.66 (w2) ms; grouping 44 us, latent rounding 44 us, combine 0.49 ms. Tried
and not kept: an L2 prefetch of the next expert's weights from the fused kernel's jobs (per line, 2 or 4 tiles
ahead): slice 193-197 -> 206-209 ms.

## Routed experts of decode steps (`moe_decode.h`, 2026-12-18)

A decode step's n rows (slots x window) make n x 10 (row, rank) pairs. Until now every pair read its expert's weights
(3.38 MiB, w1 and w2 codes and scales), also where rows had chosen the same expert: 8 slots with `--mtp 1` (16 rows)
read 14.8 GiB of experts per verify step, at DRAM speed (nsys: 60.4 ms of expert kernels, 262 GB/s). Now the step
groups its pairs by expert on the device first (`moe_group_build` of moe_prompt.h on the router's ids: one CTA, about
2 us per MoE layer) and runs kern/prod's decode loop (prod_core.cuh) over items (expert column tile, 16-row weight
tile) whose columns are all of the expert's pairs: each expert is read once per step for every row that chose it. An
expert has at most one pair per row, so the column count comes from the row count (NT 1 / 2 / 4 n8 tiles up to 8 / 16
/ 32 rows; more rows: the grouping's next column tile of 32). Still two launches per layer (w1 with the squared ReLU,
w2), inside the decode graph, no host sync; the MTP head's routed experts too. The grid: at most 16 times the CTAs
resident at once (a grid for npairs column tiles is mostly empty CTAs when rows share experts; moe_decode.cu has the
measurement).

Bits: a column's sum depends on the matrix and its K-plan only, not on how many columns share the tile (A1), and the
epilogue is the same, so every row keeps its bits. `nano_golden --trunk8 1 --head8 1`: digest 7f323aff548fb947 in the
prompt form and with `--step 1` (the prompt through decode steps), the first 40 greedy tokens equal; with `--mtp 1
--mtp-hot 32768 --timed 24` the graph equals the launches and the drafts keep the plain tokens. `nano_slots`: both forms
give the same tokens and logits bits at 1, 4, 8 and 16 slots (NT 1, 1, 2, 4), and same-prompt slots the same tokens.
`nano_engine_test` passes, also with `--mtp 1 --mtp-hot 32768`. `Forward::moe_grouped = false` keeps the per-pair form
for comparison (`nano_slots --forms 0,1,1,0`).

Measured (`nano_slots`, whole model, trunk8 + head8, `--mtp 1 --mtp-hot 32768`, greedy rounds of all slots: draft,
verify step of 2 rows per slot, accept; one load, per pair and grouped alternating A B B A, the means of the two
medians; slots 1-8 in one process, 16 in a second). Expert reads: the distinct experts of one verify step over its
pairs (the step's last round, 28 MoE layers). "same": one prompt in every slot (as the app's at-once test), "diff":
16 different questions.

| slots | prompts | expert reads per step, per pair -> grouped | step ms, per pair -> grouped | tok/s in all |
|---|---|---|---|---|
| 1 | - | 1.85 -> 1.53 GiB (83 %) | 25.3 -> 24.5 | 66 -> 69 |
| 4 | same | 7.38 -> 1.53 GiB (21 %) | 51.0 -> 28.1 | 135 -> 243 |
| 4 | diff | 7.38 -> 4.93 GiB (67 %) | 49.4 -> 40.8 | 128 -> 159 |
| 8 | same | 14.8 -> 1.53 GiB (10 %) | 83.0 -> 30.1 | 165 -> 447 |
| 8 | diff | 14.8 -> 9.16 GiB (62 %) | 88.3 -> 67.2 | 141 -> 192 |
| 16 | same | 29.5 -> 1.61 GiB (5 %) | 146.1 -> 36.2 | 201 -> 815 |
| 16 | diff | 29.5 -> 12.7 GiB (43 %) | 138.5 -> 78.7 | 189 -> 351 |

The GPU drifts between sessions: in the 8-slot part of that run it was warm (8 diff per pair 88 ms); in an earlier
session of the same binary's forms (whole grid then) 8 diff was 78.4 -> 55.5 ms, 16 diff 139.8 -> 79.7, and a later
run of the final code gave 8 diff 55.8 ms grouped.

What limits more slots now (nsys, per verify step, different prompts, grouped): 4 slots 45.9 ms of kernels (experts
21.6, K8 trunk 18.7 in 201 launches, GDP 2.3), 8 slots 55.3 (experts 30.7, trunk 17.8, GDP 3.6); per pair 8 slots
87.6 (experts 60.4). The experts read the distinct experts' bytes at DRAM speed, the trunk its 4.4 GiB likewise, so
from 4 to 8 slots the step grows by the new distinct experts (+9 ms) and the GDP states (+1.4 ms); the trunk stays.

## Rows of a decode step, sparse w2 (option `moe_sparse`, default off, pr-nano-rows, 2026-12-20)

Where a decode step's time goes as rows are added (`nano_rows`, tests/nano/rows.cpp: the whole model with the user's
"all tricks" Forward options, 8 code prompts, greedy continuation; CUDA event marks inside a one-off graph per shape,
about 11 us per mark; wall = median of the cached graph without marks). Slots x rows per slot; ms per step; experts =
the profiled w1 + w2 kernels; distinct = distinct (layer, expert) per step over the 28 MoE layers:

| shape | wall ms | experts w1 + w2 | distinct experts | wall minus experts |
|---|---|---|---|---|
| 1 x 1 | 16.5-18.7 | 4.4 | 280 | 12-14 |
| 1 x 2 | 19.5-22.1 | 7.8 | 483 | 12-14 |
| 1 x 4 | 23.8-26.6 | 11.7 | 826 | 12-15 |
| 1 x 8 | 30.5-32.4 | 19.0 | 1,369 | 11-13 |
| 1 x 16 | 44.4-50.0 | 31.4 | 2,253 | 13-19 |
| 1 x 32 | 67.4-73.6 | 46.7 | 3,441 | 21-27 |
| 8 x 1 | 37.1-37.5 | 27.1 | 1,631 | 10 |
| 8 x 2 | 45.8-54.0 | 38.5 | 2,391 | 7-15 |
| 8 x 4 | 67.0-68.4 | 50.0 | 3,585 | 17-18 |

The expert kernels already ran at 80-97 % of 270 GB/s over the distinct experts' bytes: a step's growth per row is
the new distinct experts (about 0.6-0.7 GiB per added row at first). Everything else grows by about 0.4 ms at 2 rows
and 9.5 ms at 32 (gdp input 4.1 -> 6.3, the GDP core 0.34 -> 1.7 with the states' bytes, DSA +1, shared expert +0.5,
head +0.6).

What the bytes do not need: after the activation relu(16 tanh(x / 16))^2 about 87-89 % of a pair's 4,096 hidden
values are exactly zero (1 x 1 89.1 %, 1 x 8 87.4 %, 8 x 1 85.5 %), but only 14-21 % of the 16-value blocks and about
1 % of the 64-value blocks are all zero, so kern/prod's fragment order cannot skip them. `moe_sparse` (server
`--moe-sparse`, start-nano.ps1 `-MoeSparse`, nano_engine_test `--moe-sparse 1`, nano_kl / nano_rows `--moe-sparse`)
re-lays w2 unit-major at load (`moe_sparse.h`: each hidden unit's 768 output codes contiguous, the scales per 32 units
and output; one copy, in place, 0.8 s at load) and decode's w2 reads only the units some pair of an item uses:

- Decode (`sparse_dec_kernel`): an item is (expert column tile, chain c of the 32-unit blocks b = c mod 8), a CTA of
  96 threads with 8 outputs each, a whole 384-byte unit per load; the chain's scales in shared memory, the pairs' h
  4 at a time with the union of their non-zero units as a bit mask; per pair the chain is summed in ascending unit
  order (f32 fma, zero values skipped: exact), the 8 chains meet in a fixed tree (`parts_kernel`). A row's bits
  depend on its own h alone (not on the other rows), but they are not the fragment-order products' bits.
- Prompt chunks (`units_mma_kernel`): a chunk's column tiles use most units, so they run dense f16 tensor-core tiles
  straight from the unit-major codes (e2m1 x e4m3 is exact in f16) on f16 h. w1 keeps fragment order: A16 tiles, or
  with prompt_moe4 its A4 tiles alone, which write h as A4 rows for an FP4 w2 over the unit-major codes
  (`experts_w1_grouped_a4q`, `units_a4_kernel`; see "A4 w2 with moe_sparse" below).
- Memory: decode's chain parts, rows x 10 x 8 x 768 f32 (the auto-fit counts them; nano_engine_test's 6 GiB fit gives
  12,288 instead of 16,384).

w2 kernel ms (profiled), fragment order -> sparse: 1 x 1 2.18 -> 0.97, 1 x 2 3.89 -> 1.18, 1 x 8 9.23 -> 3.50, 1 x 32
22.9 -> 11.7, 8 x 1 13.5 -> 4.2, 8 x 2 18.9 -> 7.0. Walls 1 x 1 / 1 x 2 / 1 x 4 / 1 x 8 / 1 x 16 / 1 x 32 with
moe_sparse: 15.9 / 18.0 / 26.8 / 30.2 / 39.2 / 58.5 ms.

Quality (nano_kl, 1,473 positions): moe_sparse against the same settings without it KL 0.00113 (top-1 99.19 %);
against the BF16 engine the user's settings + kv8 0.00629 (96.61 %), with moe_sparse 0.00603 (96.67 %) (0.00626,
96.81 % with the earlier scalar prompt kernel). nano_engine_test `--copy 16 --mtp 1 --mtp-hot 32768 --moe-sparse 1`: PASS.

The server, the user's all-tricks settings (8 slots, port 8095), A B B A in one session, tok/s, runs 1 and 4 without,
2 and 3 with moe_sparse (the earlier scalar prompt kernel):

| | without | with moe_sparse |
|---|---|---|
| new code C++ / C# / JS (means of 2) | 79.7 / 76.4 / 74.4 | 90.0 / 86.7 / 88.4 |
| rewrite C++ / C# / JS | 282.8 / 153.4 / 186.1 | 289.6 / 184.8 / 218.8 |
| 1 / 4 / 8 at once | 77.7 / 198.6 / 276.0 | 84.8 / 227.4 / 331.5 |
| read 16K | 5,044 / 3,737 | 2,740 / 2,745 |

New code +15 %, rewrites +11 %, 8 at once +20 %. Reading with that first prompt kernel (scalar sums per pair over
the union of units, codes re-read per 2 pairs) fell to 55 %; the tensor-core prompt kernel replaced it. A B B A of
that build (same session, same settings; runs 1 and 4 without, 2 and 3 with):

| | without | with moe_sparse |
|---|---|---|
| new code, mean of C++ / C# / JS | 80.9 / 81.9 | 89.8 / 88.6 (+9.6 %) |
| read 16K | 5,107 / 4,722 | 4,717 / 4,941 (-1.7 %) |
| read 64K | 5,031 / 5,059 | 4,633 / 4,806 (-6.4 %) |

Reading still loses a little: w1 runs A16 instead of prompt_moe4's A4 (the A4 form saved 5.5 % of a chunk), and w2 is
a plain mma.sync tile kernel (4 stages, 73 registers, 3 CTAs per SM), not the fused persistent one. An A4 w1 that
writes f16 h would take back most of it.

**A4 w1 with moe_sparse (pr-nano-w1a4, 2026-12-20).** With prompt_moe4, a chunk's w1 now runs alone on A4 rows
(`experts_w1_grouped_a4`, moe_prompt.cu `GroupA4W1`): the x rows and units of `experts_a4_x`, FusedA4T's tiles
(kFP4x2, 4 warps x 2 m16 tiles, 4 stages, 2 CTAs per SM) over GroupT's job list, and the value FusedA4T stages before
it requantizes, f16(sqrelu(sum x scale2 x unit)), stored by slot for `experts_w2_units16`. w2, decode and the weights
are unchanged. nano_long `--moe-sparse 1` and nano_kl / nano_engine_test `--prompt-moe4` are new for it.

Expert kernels per MoE layer of an 8,192-row chunk (NIBBLER_NANO_PROF, nano_long `--blocks 40 --n 16400 --chunk 8192`
on the app's code samples, the all-tricks prompt options, `--speed-forms 1,3,3,1`: both w1 forms in one process; the
16-row chunks of sections A and D left out of the per-call means): w1 A16 11.64 ms -> A4 10.16 ms (-13 %), w2 (units)
8.47 ms, so moe_sparse's experts 20.1 -> 18.6 ms. Without moe_sparse (the next process, its other kernels 3.6 %
slower): the fused A4 experts 17.3 ms (16.7 scaled by those 3.6 %), the fused A16 20.4. So the A4 w1 takes back about
half of moe_sparse's reading loss on the experts (about 95 -> 53 ms of a 1,350 ms chunk); the rest is w2 on f16 rows
(about 8.5 ms against the fused A4 w2's about 6.5). nano_long's wall reads in that process (form 1 A16 w1, form 3 A4
w1, 16,384 tokens): 5,290 / 5,149 against 5,304 / 5,315 tok/s (+1.7 %); without moe_sparse, A16 against A4 experts
5,211 / 5,104 against 5,415 / 5,402 (+4.9 %).

The server (all-tricks settings with `--moe-sparse`, port 8099, one binary: A = A16 w1, B = A4 w1, C = without
moe_sparse; runs A B C C B A and B A C C A B in one session) swung by up to 40 % between reads of the same build
(16K C 2,809 to 5,234 tok/s, 128K B 2,615 to 4,549), so only the best read of each configuration is worth comparing:
16K / 64K / 128K A 4,868 / 4,573 / 4,334, B 5,067 / 5,016 / 4,549 (+4.1 / +9.7 / +5.0 %), C 5,234 / 5,164 / 4,558.
New code C++ (writing, unchanged code): A 93.7 / 94.0 / 91.1 / 92.9, B 87.3 / 96.8 / 96.9 / 84.6, C 84.1 / 89.3 /
88.7 / 88.6 tok/s.

Quality (nano_kl against the BF16 reference, trunk8 head8 trunk4 gdp,dsa with the side file, kv8, 1,473 positions):
prompt_moe4 KL 0.00642 (top-1 96.61 %), prompt_moe4 + moe_sparse (A4 w1) 0.00655 (96.67 %). nano_engine_test `--copy
16 --mtp 1 --mtp-hot 32768 --moe-sparse 1` PASS, also with `--prompt-moe4 1`.

**A4 w2 with moe_sparse (pr-nano-w2a4, 2026-12-20).** With prompt_moe4, w1 now writes h as A4 rows and w2 runs on them
with FP4 tensor cores straight from the unit-major codes; the default of prompt_moe4 + moe_sparse (`Forward::w2a4`;
`NIBBLER_NANO_W2A4=0` at start, nano_kl `--w2a4 0`, nano_long form bit 4 bring back the f16 form). Decode is unchanged.

- w1 (`experts_w1_grouped_a4q`, moe_prompt.cu `GroupA4W1Q`): GroupA4W1's jobs with FusedA4T's w1 epilogue: the job's
  f16(sqrelu) staged in 8 KiB of shared memory, then quantized into the slots' A4 rows (unit kA4UnitH, 4,608 bytes in
  the f16 rows' 8,192). Quantizing inside the epilogue writes 377 MB per 8,192-row chunk and layer instead of 671; a
  separate pass over f16 h would add 671 MB read + 377 MB written (about 4 ms of DRAM time per layer), so it was not
  built.
- w2 (`experts_w2_units_a4`, moe_sparse.cu `units_a4_kernel`): an item is (column tile, 256 outputs), 4 warps of 64
  outputs (4 m16 tiles) x 32 pairs (4 n8 tiles), K steps of 64 units, 3 stages of cp.async (codes [64 units][128 B]
  with an XOR swizzle so the fragment loads hit 32 banks, h [32][64 B], the weights' two 32-unit scale blocks, h's
  scale words). The weights are the A operand, as in FusedA4T: lane (g, t) loads one 4-byte code word (outputs 64 w +
  8 g .. + 7) of each of its 16 units and transposes the 8 x 8 nibbles in registers (16 byte permutes and 16 logic
  ops per 8 x 8), output 64 w + 8 g + i being row g + 8 (i & 1) of m16 tile i / 2; so a thread's 8 outputs of a pair
  are one 16-byte bf16 store, no shared-memory epilogue. h fragments and scales as FusedA4T's. 143 registers, 3 CTAs
  per SM (3 stages were 3.2-4.3 % faster per call than 4 stages with 2 CTAs, alternating by MoE layer in one process,
  both parities).
- Bits: per output and pair the same mma sequence as FusedA4T's w2 jobs (the same A and B values, K steps ascending,
  term 0 then term 1, one accumulator) and the same hq bits, so prompt rows have exactly prompt_moe4's bits without
  moe_sparse: nano_long's streams digest is the same with and without moe_sparse (blocks 0..3, golden prompt,
  160d25225e4171ee, also on Linux; blocks 0..5 on code, 2683014bfbf11c6d; all 40 blocks, 16,400 code tokens,
  b66f62c7d68a3006); the f16 form gives 8e0b8e2322faed49 on the first.

Quality (nano_kl, BF16 reference, trunk8 head8 trunk4 gdp,dsa with the side file, kv8, prompt_moe4, 1,473 positions):

| form | KL | top-1 |
| --- | --- | --- |
| without moe_sparse (fused A4) | 0.00642 | 96.61 % |
| moe_sparse, A4 w1 + f16 w2 (before) | 0.00655 | 96.67 % |
| moe_sparse, A4 w1 + A4 w2 (new) | 0.00642 | 96.61 % |

Against a dump of the form without moe_sparse: the new form KL 0.00000 (largest 0.0000, top-1 100 %), the f16 form
0.00121 (99.25 %). nano_engine_test `--copy 16 --mtp 1 --mtp-hot 32768 --moe-sparse 1 --prompt-moe4 1`: PASS.

Expert kernels per MoE layer of an 8,192-row chunk (NIBBLER_NANO_PROF with NIBBLER_NANO_PROF_MIN=8192, which leaves
the short chunks out; nano_long `--blocks 40 --n 16400 --chunk 8192`, the app's code samples, the all-tricks prompt
options; w2 with 4 stages here):

| form | w1 ms | w2 ms | experts ms |
| --- | --- | --- | --- |
| 1: A16 w1 + f16 w2 | 12.62 | 9.72 | 22.34 |
| 3: A4 w1 + f16 w2 (before) | 10.54 | 9.72 | 20.26 |
| 7: A4 w1 + A4 w2 (new) | 11.48 | 5.56 | 17.04 |
| without moe_sparse, fused A16 (next process) | | | 21.20 |
| without moe_sparse, fused A4 (next process) | | | 17.18 |

The process without moe_sparse ran its compute-bound kernels 5-6 % faster (GDP input 7.10 against 7.52 ms; the
memory-bound stream writes equal): a lower clock in the first, not moe_sparse. For one clock, NIBBLER_NANO_SHADOW_FUSED=1
(timing only) runs the fused A4 kernel on the same grouping before the real products in a moe_sparse process (its w1
writes the same hq, its w2 reads the unit-major bytes as fragment order: the same bytes and instructions, and the real
w2 overwrites its y; the digest stays b66f62c7d68a3006). In one such process (a hot GPU: GDP input 8.19 ms) the fused
A4 kernel took 19.82 ms per layer, the new w1 + w2 12.46 + 6.09 = 18.55 ms (-6.4 %), and the f16 form in its own reads
10.83 + 10.50 = 21.33. So the A4 w1 costs 0.9-1.6 ms more than the f16-storing one (the requantization), the A4 w2
saves 4.2-4.4 ms, and moe_sparse's prompt experts are now slightly faster than prompt_moe4's fused kernel. The w2 is
near its bytes: about 0.85 GB of w2 codes and scales, 0.38 GB of A4 h and 0.13 GB of y per layer at 270 GB/s are
5.0 ms. The A4 w1 (11.5 ms against about 4.8 ms of bytes) is now the larger part.

nano_long's wall reads (tok/s; every read of the run listed; forms of one process interleaved, runs of processes in
the order of the rows; S = moe_sparse, N = without; the profiler on only in the rows marked profiled):

| run | form 1 (A16 w1, f16 w2) | form 3 (A4 w1, f16 w2) | form 7 (A4 w1, A4 w2) | N: fused A4 |
| --- | --- | --- | --- | --- |
| 16K S, profiled | 5,181 4,794 4,693 4,436 | 5,335 5,129 4,763 4,662 | 5,532 5,479 4,971 4,955 | |
| 16K N, profiled (fused A16: 5,004) | | | | 5,413 5,410 5,286 5,007 |
| 16K S | 5,290 4,894 | 5,413 5,208 | 5,542 5,474 | |
| 16K N (fused A16: 4,821 4,747) | | | | 5,126 5,087 |
| 16K N (fused A16: 4,810 4,737) | | | | 5,106 5,103 |
| 16K S | 4,575 4,662 | 4,817 4,854 | 5,068 5,142 | |
| 8K S | 4,430 4,791 4,780 4,737 | 5,013 5,015 4,959 4,931 | 5,224 5,115 5,210 5,178 | |
| 8K N (fused A16 mean 5,447) | | | | 6,043 5,999 5,718 5,687 |
| 8K N (fused A16 mean 5,567) | | | | 6,009 5,987 5,828 5,658 |
| 8K S | 5,297 5,241 5,105 4,943 | 5,434 5,438 5,298 5,118 | 5,627 5,633 5,516 5,368 | |
| 8K N | | | | 5,395 5,467 5,525 5,377 5,302 5,347 5,361 5,368 |
| 8K S | | 5,025 4,912 4,891 4,690 | 5,257 5,151 5,034 5,112 | |
| 8K S | | 4,626 4,872 4,848 4,824 | 5,177 5,178 5,103 5,086 | |
| 8K N | | | | 4,972 5,082 5,053 5,047 5,055 5,036 5,072 4,976 |
| 8K N | | | | 4,977 4,935 4,939 4,947 4,939 4,938 4,927 4,881 |
| 8K S | | 4,665 4,672 4,683 4,676 | 4,971 4,968 4,975 4,961 | |

Inside every moe_sparse process form 7 beats form 3: +3.8 to +5.6 % at 16K, +4.0 to +7.2 % at 8K. Against the
processes without moe_sparse the GPU's drift is as large as the difference: 16K S N N S 5,307 against 5,105 (+3.9 %),
8K S N N S 5,358 against 5,862 (-8.6 %), N S S N 5,137 against 5,214 (-1.5 %), S N N S 5,053 against 4,986 (+1.3 %).

The server (the all-tricks settings of start-nano.ps1 -Best, port 8097, one binary with the final 3-stage w2: A =
moe_sparse, B = moe_sparse with NIBBLER_NANO_W2A4=0, C = without moe_sparse; A B C C B A, three reads of 28,515 tokens
each, tok/s):

| A (A4 w2) | B (f16 w2) | C (fused A4) |
| --- | --- | --- |
| 5,294 5,325 5,328 | 4,910 5,150 5,141 | 5,282 5,340 5,328 |
| 5,265 5,328 5,335 | 5,110 5,151 5,166 | 5,276 5,327 5,326 |

Warm reads (the second and third of each): A 5,329, B 5,152, C 5,330 tok/s: the A4 w2 reads 3.4 % faster than the f16
w2 and as fast as without moe_sparse, so moe_sparse no longer costs reading at 32K.

**A4 w1 wide (pr-nano-w1fast, 2026-12-20).** The A4 w1 of prompt_moe4 + moe_sparse (`experts_w1_grouped_a4q`) now runs
on 256 x 64 tiles (moe_prompt.cu `GroupA4W1W`, `W1WideCfg`: 8 x 2 warps of 2 m16 x 4 n8 tiles, 4 stages, 2 K steps
per barrier, 1 CTA of 16 warps per SM) over a second tile list of the grouping (`MoeGroup::qt2`: 64 pairs per tile,
built by the same grouping kernel), instead of GroupA4W1Q's 128 x 32 (4 warps, 2 CTAs per SM). The same bits: an
output's sum depends only on its own row and column (lab/mma), the operands, mma order, staged f16(sqrelu) and
quantizer are GroupA4W1Q's. `NIBBLER_NANO_W1WIDE=0` at start (`Forward::w1wide`, nano_long form bit 8) brings back the
128 x 32 tiles.

Where the time went (Nsight Compute on a stand-alone harness with this file's kernels, synthetic weights and skewed
routing, 81,920 pairs = one 8,192-row chunk; 10.8 ms there as in the engine): 8 warps per SM (2 CTAs of 4, held by
40 KiB of shared memory each), tensor pipe 23 % busy, L2 34.8 % of its peak, IPC 1.04; per instruction 2.1 cycles
waiting on fixed latency, 2.0 on L2/DRAM loads, 0.6 on barriers; the largest single stall the barrier after the cp.async
wait. Per warp and job about 1,330 instructions in the K loop (12 steps of 15 FP4 mma and 19 shared loads) and about
1,930 in the epilogue (stores with sqrelu 918, quantizer 889), so the epilogue was ~38 % of the samples; without it
the kernel took 6.5 ms, with only the stores 8.4, with only the quantizer 8.6. Bytes: 7.3 GB read from L2 (83 % hits),
0.97 GB filled from DRAM (about the unique weights and x rows) and 0.44 GB written: a DRAM floor of about 5.2 ms.

Candidates (harness ms per call, the baseline 10.4-10.5 in the same runs; every form's hq bit-identical to the
baseline's, 377 MB compared): sqrelu through a 7 KiB lookup table (by bf16 bits) 10.87 (slower); padded xs rows 10.45; other stages
and K steps per barrier ~10.5; 64 x 32 tiles at higher occupancy 10.1-10.3; 128 x 64 with 8 warps 10.22, 16 warps 9.6;
256 x 32 10.74; 256 x 64 with 8 warps 9.0-9.2; an epilogue deferred into the next job's K loop (tile_core change, the
job's stores and quantizer in pieces between its phases) 9.8 on 128 x 32 (-5.5 %), 9.8 on 128 x 64, 10.8 and 13.2
(register spills) on 256 x 64; **256 x 64 with 16 warps 8.18-8.65, median 8.37 (-20 %)**, with 1 K step per barrier
8.53, 3 stages 8.60, without epilogue 5.33. Kept: 256 x 64 with 16 warps, the padded xs (stores of lanes t in different
banks) and a quantizer that skips whole warps of columns past the expert's pairs. Not kept: the table, the deferred
epilogue (tile_core unchanged). On the wide form ncu shows the tensor pipe 28 % busy, 3.9 GB of L2 reads (each x row
and weight tile read half as often), the barrier now the largest stall: the epilogue (3 ms of the 8.4) is what is left.

Engine, one binary, per MoE layer of an 8,192-row chunk (NIBBLER_NANO_PROF, NIBBLER_NANO_PROF_MIN=8192; nano_long
`--blocks 40 --n 16400 --chunk 8192`, the all-tricks prompt options + moe_sparse; processes in the order new old old
new): w1 8.58 / 10.90 / 10.84 / 8.85 ms (8.71 against 10.87, -19.9 %); w2 5.13 / 5.16 / 5.15 / 5.21 (the clock alike).
Every run's streams digest b66f62c7d68a3006 (all 40 blocks, 16,400 code tokens), the golden prompt (blocks 0..3)
160d25225e4171ee with both forms, 8,208 code tokens a51c339799343f89 with both; nano_engine_test `--copy 16 --mtp 1
--mtp-hot 32768 --moe-sparse 1 --prompt-moe4 1`: PASS. nano_long's wall reads (tok/s, forms
of one process interleaved; form 7 = wide w1, form 15 = 128 x 32; each read listed):

| run | form 7 (wide w1) | form 15 (128 x 32) | |
| --- | --- | --- | --- |
| 16K, 7 15 15 7 7 15 15 7 | 5,777 5,758 5,757 5,583 | 5,514 5,516 5,510 5,392 | +4.3 % |
| 8K, same order | 5,394 5,472 5,413 5,385 | 5,231 5,238 5,161 5,167 | +4.2 % |
| 8K, 15 7 7 15 15 7 7 15 | 5,792 5,666 5,806 5,799 | 5,609 5,471 5,553 5,551 | +3.9 % |
| 16K, same order | 5,318 5,310 5,187 5,165 | 5,134 5,069 5,013 4,937 | +4.1 % |

The server (start-nano.ps1 -Best's arguments, started through tools\gpu.ps1 on port 8097, one binary: A = wide w1,
B = `NIBBLER_NANO_W1WIDE=0`; three code reads per run, tok/s; two sessions of runs back to back):

| order | A (wide w1) | B (128 x 32) |
| --- | --- | --- |
| A B B A, reads of 26,145 tokens | 5,152 5,271 5,338 / 5,446 5,455 5,461 | 5,176 5,178 5,187 / 5,172 5,160 5,239 |
| B A A B, reads of 28,057 tokens | 5,478 5,510 5,522 / 5,484 5,499 5,498 | 5,292 5,290 5,291 / 5,290 5,291 5,305 |

Means A 5,354 against B 5,185 (+3.3 %; A's first read was the session's first) and A 5,499 against B 5,293 (+3.9 %).
Decode is unchanged (prompt chunks only). Linux (WSL): the golden prompt's digest 160d25225e4171ee with both forms.

## Decode step: bytes against time, PDL, graph branches (pr-nano-decode, 2026-12-20)

Where the time of a one-row decode step goes, against the bytes it must read (start-nano.ps1 -Best's formats: trunk8,
head8 + head screen, trunk4 gdp,dsa,dense,shared from the calibrated side file, mtp 1 with 32,768 hot ids, copy 32,
kv8, moe_sparse). Bytes from the loaded weights (`nano_rows --bytes 1`), ms at 270 GB/s; "measured" is the step's
time with that part run twice instead of once (`nano_rows --ablate <bit>`, bits 14..18 of `Forward::ablate`; A B B A
in one process against the plain graph), where such a bit exists:

| part | format | MB | ms at 270 GB/s | measured (part twice) | gap |
|---|---|---|---|---|---|
| GDP input product | NVFP4 | 1,024.5 | 3.79 | 3.75 | none (273 GB/s) |
| GDP output product | NVFP4 | 84.9 | 0.31 | | |
| GDP states (read and write) | f32 | 56.8 | 0.21 | | |
| DSA input product | NVFP4 | 63.7 | 0.24 | | |
| DSA output product | NVFP4 | 56.6 | 0.21 | | |
| DSA indexer | BF16 | 31.7 | 0.12 | | |
| dense w1 + w2 | NVFP4 | 169.8 | 0.63 | | |
| router | BF16 | 88.1 | 0.33 | | |
| latent down + up | K8 | 132.5 | 0.49 | | |
| shared expert w1 + w2 | NVFP4 | 396.4 | 1.47 | 1.43 | none (277 GB/s) |
| head screen | NVFP4 | 454.0 | 1.68 | | |
| routed experts w1 (280 distinct) | NVFP4 | 495.5 | 1.84 | 1.81 | none (274 GB/s) |
| routed experts sparse w2 (units in use) | NVFP4 | 82 | 0.30 | 0.63 | 0.33 (131 GB/s) |
| **sum** | | **3,136** | **11.6** | | |

The step took 13.6-13.7 ms (graph, median) at the start, so about 2 ms above the bytes' floor; with two rows
(a draft) 15.6, 8 slots x 1 row 27.4. The ablations and the profile's marks (about 11 us each, so only their order
counts) put the rest in many small kernels rather than in any one product: reading the streams again after each of the
72 writes +0.28 ms (about 4 us a kernel), the routed branch as a whole +3.56 ms twice against its 2.85 ms of bytes
(router, route, grouping, latent rounding, w1, sparse w2, parts, combine), route +0.11-0.14, grouping +0.06-0.10,
combine +0.05, parts +0.02, latent rounding +0.01, the f16 rounding in front of the NVFP4 products and sqrelu about 0.
Sparse w2 is the one product below DRAM speed: at 8 x 1 its second run costs 4.62 ms for 462 MB (100 GB/s).

The heavy products run at bandwidth; what was left is the gaps between kernels (a kernel in a graph starts only after
the previous one ends: about 1 us each, lab/graph) and parts that need not wait for each other. Kept (bit-identical;
`nano_long --n 8192 --trunk8 1` streams digest 27a0274971d0140f, nano_golden `--trunk8 1 --head8 1 --mtp 1 --mtp-hot
32768` digest b25dc85aa103ae58 and its drafts and tokens, nano_engine_test `--copy 16 --mtp 1 --mtp-hot 32768
--moe-sparse 1 --prompt-moe4 1` PASS, all with the three changes on):

- **PDL for the Nano kernels** (`pdl.cuh`): embed, the stream reads and writes, norms, sqrelu, route, gather, combine,
  argmax, bf16 rounding, the grouping, sparse w2 and its parts, the head screen's seven kernels now launch with
  programmatic dependent launch, as kern/prod, kern/gdp and kern/dsa already did: each lets the next kernel launch
  at once and waits for the previous one before it touches memory, so a product prefetches its weights while the
  small kernel before it runs. `NIBBLER_NANO_PDL=0`: plain launches.
- **Graph branches** (decode only): the shared expert runs on a second stream beside the routed branch (its own f16
  x rows, w1 rows and activation rows, 3 x 4.3 MB at -Best's 264 decode rows, because the routed branch's work memory
  overlaps fproj_ and bmid_), and the indexer's products beside the attention input product. Not while a probe reads
  buffers or the profile marks parts. `NIBBLER_NANO_FORK=0` (read at create): one chain.
- **GDP state before the wait** (`gdp::Layer::early`, decode): the core loads its states while the input product
  ends; legal because the row tables are host-written before the graph launch and only the layer's own kernel writes
  its state, once per step. `NIBBLER_NANO_GDP_EARLY=0`: after the wait.

nano_rows walls (ms, graph medians of 31 steps; separate processes):

| change | order | 1 x 1 | 1 x 2 | 1 x 4 | 8 x 1 |
|---|---|---|---|---|---|
| PDL (session 1) | off on on off | 13.63 13.44 13.45 13.65 | 15.57 15.36 15.39 15.58 | | 27.43 27.16 27.24 27.55 |
| graph branches, with PDL + early (session 1) | off on on off | 13.44 12.97 12.92 13.39 | 15.32 14.98 14.97 15.31 | | 27.21 26.89 26.97 27.18 |
| all three (session 2) | off on on off | 13.85 12.89 12.89 13.71 | 15.92 14.93 14.93 15.85 | 19.75 18.24 18.25 19.29 | 28.26 27.30 27.52 29.30 |
| GDP early alone, with PDL + branches (session 2) | off on on off | 12.98 12.92 12.89 12.96 | 14.93 14.89 15.02 15.18 | | |

All three: 1 x 1 13.78 -> 12.89 ms (-6.5 %), 1 x 2 15.89 -> 14.93 (-6.0 %), 1 x 4 19.52 -> 18.25 (-6.5 %), 8 x 1
28.78 -> 27.41 (-4.8 %; one off run was slow). PDL alone about -1.4 %, the branches -3.5 % at one row and -1 % at
8 x 1, early -0.5 % at one row.

The server (start-nano.ps1 -Best's arguments, started through tools\gpu.ps1 on port 8097, one binary: A =
`NIBBLER_NANO_PDL=0 NIBBLER_NANO_FORK=0 NIBBLER_NANO_GDP_EARLY=0`, B = the defaults; the app's three new-code and three
rewrite tests, seed 42, no thinking, no prompt cache; tok/s, drafts taken in brackets):

| run | C++ new | C# new | JS new | C++ rewrite | C# rewrite | JS rewrite | mean of 6 |
|---|---|---|---|---|---|---|---|
| 1 A | 100.1 (54.1 %) | 101.2 (53.7 %) | 103.3 (55.5 %) | 295.6 | 214.3 | 241.3 | 176.0 |
| 2 B | 103.8 (57.7 %) | 105.0 (59.0 %) | 105.3 (60.0 %) | 304.3 | 212.9 | 241.6 | 178.8 |
| 3 B | 103.6 (54.2 %) | 103.8 (54.3 %) | 106.6 (60.3 %) | 305.0 | 208.5 | 239.5 | 177.8 |
| 4 A | 100.7 (54.1 %) | 101.0 (53.7 %) | 101.5 (55.1 %) | 296.7 | 209.6 | 242.0 | 175.3 |

New code 101.3 -> 104.7 tok/s (+3.3 %), rewrites 249.9 -> 252.0 (+0.8 %; their rounds are wide copy windows, where
the step is the experts' bytes), mean of the six 175.6 -> 178.3 (+1.5 %). The drafts' counts differ between runs of
the same form because copy windows are sized by measured round times (engine.cpp); the tokens are the model's either
way. Steplog of a B run (NIBBLER_NANO_STEPLOG, new code): round median 15.80 ms = draft 0.93 + step 14.78 + emit
0.07, about 0.01 ms between rounds: the host adds nothing.

**Drafts.** Greedy MTP rounds of slot 0 on the 8 code prompts (`nano_rows --rounds 96`, 768 rounds, the new build):
70.2 % of the drafts taken, a round 15.9 ms = draft 0.94 + verify step of 2 rows 14.8 + accept 0.01; 107-108 tok/s.
A drafted row costs 1.9-2.0 ms of verify against the one-row step plus the 0.94 ms draft (0.80 ms of bytes: the
draft's K8 linears 78.7 MB, the hot head 100.8 MB, its experts 35.4 MB). The hot id set, same rounds:

| hot set | drafts taken | draft ms | tok/s |
|---|---|---|---|
| 32,768 K8 rows (as served) | 70.2 % | 0.94 | 107.2 (108.1 in a later run) |
| whole head (the screen) | 74.9 % | 2.28 | 94.8 |
| 65,536 K8 | 72.4 % | 1.30 | 106.4 |
| 131,072 K8 | 73.7 % | 2.01 | 102.2 |
| 32,768 NVFP4 rows from the screen | 69.8 % | 0.78 | 108.0 |
| 65,536 NVFP4 | 72.1 % | 0.99 | 108.0 |
| 98,304 NVFP4 | 73.4 % | 1.20 | 105.5 |

A larger set takes 2-4 points more drafts but costs as much draft time as it saves; NVFP4 hot rows (gathered from
the head screen: 0.56 instead of 1 byte a weight) tie within the noise (+0-0.7 %), so that form was removed again.
The ranking of the set (hot_vocab.inc, then id order) was not changed here (it was later: "MTP drafts: the MTP block
in 4 bits, hot ids from the model's output").

**Tried, not kept:**

- Sparse w2's scale loads as 8 independent 16-byte loads in registers before the item's barrier (in flight
  together, the first h rows read meanwhile): slower, 1 x 1 12.92 against 13.20 ms with the old loop (old new new old,
  same bits). The loop stays.
- The draft pass's shared expert on the second stream beside its routed experts: draft 0.93 -> 0.91 ms (the same
  drafts); not worth the code.

**Not done:** the remaining int8 groups in 4 bits (latent: KL 0.0139 against 0.006 in "Which groups in 4 bits",
far past +10 %); fusing route, grouping and gather into one kernel, the parts sum into the combine, or the stream
reads into their consumers (about 0.1-0.3 ms each by the ablations); sparse w2's own latency at 8 rows (100 GB/s).
`Forward::ablate` keeps its timing-only bits (forward.h lists them) for such measurements.

## MTP drafts: the MTP block in 4 bits, hot ids from the model's output (pr-nano-q2, 2026-12-20)

Levers 12 and 13 of LEVERS.md. Neither changes a token: verification stays on the trunk and the whole head. That was
checked on every run below. nano_rows `--rounds` now prints a digest of each prompt's first N + 1 tokens, which is as
many as any draft rate gives. The server's sampled texts (seed 42) were compared too.

**Lever 12: the MTP block in NVFP4** (`--trunk4 gdp,dsa,dense,shared,mtp`). The MTP block's linears are rounded at load
(searched E4M3 scales, as trunk4 does without the side file, which holds no MTP matrix). They are 45.6 MB instead of
78.7 MB as K8 (nano_rows `--bytes 1`). The draft pass's bytes drop from 0.80 to 0.67 ms at 270 GB/s (the hot head's
100.8 MB and the 10 experts' 35.4 MB are unchanged). The trunk is not touched.

nano_rows `--rounds` (greedy, slot 0, -Best's formats otherwise; separate processes; draft ms median of the rounds):

| prompts | set | trunk4 | drafts taken | tokens / round | draft ms | tokens digest |
|---|---|---|---|---|---|---|
| 8 code (nano_rows), 96 rounds each | old | gdp,dsa,dense,shared | 70.18 % (x2) | 1.702 | 1.02 / 0.94 | (A B B A, old digest) |
| | old | + mtp | 70.05 % (x2) | 1.701 | 0.84 / 0.81 | (A B B A, old digest) |
| | new | + mtp | 72.92 % | 1.729 | 0.81 | cfb8b26dc0618fbf |
| | new | gdp,dsa,dense,shared | 72.14 % | 1.721 | 1.01 | cfb8b26dc0618fbf |
| | old | gdp,dsa,dense,shared | 70.18 % | 1.702 | 0.94 | cfb8b26dc0618fbf |
| 10 held out (hot_prompts_eval.txt), 160 rounds each | new | gdp,dsa,dense,shared | 61.56 % (x3) | 1.616 | 0.93 / 0.94 / 0.95 | e5a552fe5ff4d5c2 |
| | new | + mtp | 61.50 % | 1.615 | 0.81 | e5a552fe5ff4d5c2 |

The draft costs 0.13-0.16 ms less per round, which is what the bytes predict. The drafts taken change by -0.13 to +0.8
points: the NVFP4 rounding tips a few near-ties either way. That is about 0.8 % of a 15.9 ms round.

**Lever 13: hot ids ranked by the model's own output.** The old ranking (tests/nano/hot_vocab.py, now
`hot_vocab_text.inc`) counted this repo's public text. Only 15,391 ids occur there twice or more. The rest of the 32,768
came from ascending ids, starting with the 1,000 specials. The new ranking (tests/nano/hot_out.py, `hot_vocab.inc`)
works in three steps:

- gen: the q2 server with -Best's settings answered the 109 prompts of `tests/nano/hot_prompts_build.txt`. That file
  holds code in 20 languages, explanations, reviews, stories, essays, letters, guides and five prompts in German,
  French and Spanish, all written for it. Each prompt ran greedy and sampled (the server's default sampling, seed
  1000 + prompt), thinking off and at most 800 tokens. The thinking the model writes anyway (`reasoning_content`) was
  counted too. In all 156,576 tokens, about 10 minutes of GPU in two server sessions (with the held-out answers below).
- rank: the 13,741 ids the model wrote, by count, then the old ranking, then ascending ids.
- Held out: `tests/nano/hot_prompts_eval.txt` holds the app's three new-code and four free prose tests, plus three
  more. None of them was used to build the ranking.

Share of the held-out answers' tokens (20 answers, greedy and sampled, 19,289 tokens) inside the engine's hot set of
K ids (`hot_out.py cover`):

| ranking | 16,384 | 24,576 | 32,768 | 40,960 | 65,536 |
|---|---|---|---|---|---|
| old (repo text) | 82.05 % | 86.06 % | 88.08 % | 89.84 % | 93.41 % |
| model output, greedy only (78K tokens) | 90.08 % | 92.43 % | 93.07 % | 93.54 % | 95.28 % |
| model output, sampled only (79K) | 90.65 % | 92.87 % | 93.45 % | 93.86 % | 95.55 % |
| **greedy + sampled, ids seen once or more (kept)** | 91.12 % | 93.81 % | 94.22 % | 94.56 % | 96.04 % |
| greedy + sampled, ids seen twice or more | 90.41 % | 92.38 % | 92.96 % | 93.45 % | 95.17 % |

At 32K the new set misses 5.8 % of the tokens the model writes, against 11.9 % before. The misses that are left are
topic words: TTL, heating, keeper, bottle, refrigerator, expiration. Only 0.8 points of them occur in the request's own
prompt. That is what the Qwen engine's "prompt ids outside the hot set" would add (src/kern/draft README); the Nano
engine does not have it.

nano_rows `--rounds` on the held-out prompts, old against new set (trunk4 gdp,dsa,dense,shared; NIBBLER_NANO_HOT_ORDER
gives one binary either set; A B B A):

| run | set | drafts taken | tokens / round | draft ms | round ms (tok/s) |
|---|---|---|---|---|---|
| 1 | old | 59.62 % | 1.596 | 0.96 | 16.59 (96.2) |
| 2 | new | 61.56 % | 1.616 | 0.93 | 15.78 (102.4) |
| 3 | new | 61.56 % | 1.616 | 0.94 | 15.95 (101.3) |
| 4 | old | 59.62 % | 1.596 | 0.94 | 16.10 (99.1) |

The tokens were the same in all four runs (e5a552fe5ff4d5c2). The drafts taken went from 67.5 to 69.5 % on the four
code prompts and from 54.4 to 56.3 % on the six prose prompts. On nano_rows' 8 code prompts they went from 70.18 to
72.14 %. That is +1.1-1.3 % tokens per round at the same draft time. The round times above include another agent's
GPU jobs between the runs (the first run waited for one), so the tok/s column is noise. The gain is the tokens per
round.

Set sizes with the new ranking, the held-out prompts: 24,576 ids 61.31 % taken, draft 0.87 ms; 32,768 61.56 %,
0.93-0.94; 40,960 61.56 %, 1.04. 40K takes no more drafts and costs 0.1 ms. 24K is 0.25 points behind for 0.07 ms
less, about +0.3 % by arithmetic, which is within the noise. 32K stays.

**Server** (the q2 build with -Best's arguments, started through tools\gpu.ps1 on port 8099, one load per run; the app's
three new-code and four free prose tests one at a time, seed 42, no thinking, the server's sampling; tok/s, the
server's drafts in brackets: MTP and copy drafts together). A = old set, B = old set + mtp in 4 bits, C = new set,
D = new set + mtp in 4 bits; order A B C D D C B A in one session, while other agents' GPU programs ran in between:

| run | C++ new | C# new | JS new | story | essay | explain | letter | new code | prose |
|---|---|---|---|---|---|---|---|---|---|
| A1 | 95.1 (57.4 %) | 97.9 (59.5 %) | 98.3 (61.1 %) | 86.2 (40.3 %) | 94.3 (51.0 %) | 92.7 (50.1 %) | 118.5 (66.1 %) | 97.1 | 97.9 |
| B1 | 102.6 (59.7 %) | 100.4 (58.7 %) | 100.3 (59.9 %) | 84.3 (40.1 %) | 95.5 (51.9 %) | 95.3 (50.3 %) | 119.3 (66.0 %) | 101.1 | 98.6 |
| C1 | 100.7 (58.4 %) | 103.0 (60.2 %) | 100.0 (60.9 %) | 84.5 (42.5 %) | 91.9 (54.0 %) | 91.9 (52.0 %) | 117.8 (67.3 %) | 101.2 | 96.5 |
| D1 | 100.6 (58.0 %) | 93.2 (56.8 %) | 106.5 (62.1 %) | 81.4 (42.6 %) | 93.5 (54.5 %) | 85.1 (52.2 %) | 104.0 (65.9 %) | 100.1 | 91.0 |
| D2 | 103.2 (59.1 %) | 103.2 (59.6 %) | 99.7 (61.8 %) | 81.3 (43.0 %) | 95.5 (54.5 %) | 97.7 (52.2 %) | 118.8 (65.6 %) | 102.0 | 98.3 |
| C2 | 95.5 (58.3 %) | 97.8 (60.7 %) | 103.3 (61.6 %) | 85.7 (42.1 %) | 93.5 (52.5 %) | 94.0 (52.0 %) | 116.3 (66.2 %) | 98.9 | 97.4 |
| B2 | 102.7 (58.3 %) | 102.9 (58.3 %) | 106.6 (61.7 %) | 85.7 (40.8 %) | 93.3 (51.9 %) | 92.8 (50.3 %) | 119.3 (65.4 %) | 104.1 | 97.8 |
| A2 | 97.4 (58.2 %) | 102.2 (59.5 %) | 101.4 (60.7 %) | 84.3 (40.2 %) | 88.7 (49.9 %) | 94.2 (47.0 %) | 117.6 (62.7 %) | 100.3 | 96.2 |

The texts of all eight runs are the same, test for test (1,536 / 1,536 / 1,536 / 1,200 / 1,049 / 987 / 800 tokens).

- mtp in 4 bits: new code A 98.7 -> B 102.6 (+3.9 %), C 100.0 -> D 101.0 (+1.0 %); prose A 97.1 -> B 98.2 (+1.2 %),
  C 97.0 -> D2 98.3 (+1.4 %; D1's prose, 91.0, had two slow tests, letter 104 and explain 85, which looks like a
  disturbance). Consistently ahead and about what the 0.13 ms predict, within the session's few-percent spread.
- new set: prose drafts taken +1-3 points in every test (story 40.2 -> 42.3 %, essay 50.5 -> 53.3, explain 48.6 -> 52.0,
  letter 64.4 -> 66.8; A against C), new code +0.6 points (59.4 -> 60.0 %). In tok/s the effect is below this
  session's spread: new code A 98.7 -> C 100.0, B 102.6 -> D 101.0; prose A 97.1 -> C 97.0, B 98.2 -> D2 98.3. The
  server's draft counts also hold the copy drafts, which the hot set does not touch. The deterministic nano_rows
  counts above (+1.1-1.3 % tokens per round, same draft time) are the measurement; the server does not contradict
  them, and cannot resolve them.

Kept: the new ranking as the compiled-in `hot_vocab.inc`. `NIBBLER_NANO_HOT_ORDER=<file of int32 ids>` takes any other
ranking for A B runs; the old one is `hot_vocab_text.inc`. Also kept: `mtp` in -Best's trunk4 groups
(start-nano.ps1). More generated text would raise the coverage a little further: doubling it from 78K to 157K tokens
took 1.2 points at 32K. Prompt ids added to the hot set per request would add about 0.8 points. Neither was done.

## CTA placement under PDL (lever 7 follow-up, pr-nano-mk, 2026-12-20)

Lever 7 (one persistent kernel) was stopped: lab/mk found the best persistent form only 0.15-0.25 ms ahead of a tuned
PDL chain (a PDL boundary costs 0.30 us, a grid barrier 0.59, an atomic barrier 0.69), and its first step here, one
persistent kernel per MoE block (`moe_mk.cu`, `Forward::mk` / `NIBBLER_NANO_MK`, default off, kept in the tree), was
slower: nano_rows mk off on on off at 1 x 1 14.19 15.12 15.32 14.10 ms (+7.7 %), 8 x 1 28.54 30.51 31.60 28.36
(+9.1 %), with an acquire per poll in its waits (a relaxed-poll version is built but was not measured; no exactness
test was run on it). The lab's other finding was that under PDL the CTAs of overlapping kernels land unevenly and that
capping each product at exactly 48 x k CTAs made its chain 0.5 ms faster, plus 0.05-0.1 ms from an L2 prefetch of
each product's first weights before its PDL wait. Measured here:

**Where the CTAs land** (`nano_rows --ctalog <prefix>` in a build with `NIBBLER_CMAKE_ARGS=-DCMAKE_CUDA_FLAGS=-DFP4_CTALOG=1`: every CTA of the
kern/prod, K8, routed-expert and sparse w2 kernels records its SM, start, PDL-wait release and end, src/kern/prod
ctalog.h; `tools/nano_ctalog.py` groups them by launch). One -Best step at 1 x 1; work = first wait release to last
CTA end, per launch; per SM = that launch's CTAs on one SM, min-max over the 48 SMs (means over the launches):

| kernel (grid x threads) | launches | work us | CTAs per SM | SMs empty | most at once on one SM |
|---|---|---|---|---|---|
| GDP input, NVFP4 K 3072 (579 x 128) | 32 | 114 | 9.8-15.3 | 0 | 4.0-4.1 |
| routed w1 (640 x 128) | 28 | 72 | 9.9-19.5 | 0 | 5.0-6.5 |
| head screen, NVFP4 (4096 x 128) | 1 | 1,648 | 67-168 | 0 | 3-5 |
| NVFP4 K 4096 (192 x 256) | 36 | 31 | 2.0-5.6 | 0.1 | 1.4-2.0 |
| sparse w2 (80 x 96) | 28 | 36 | 0-5 | 24.8 | 1.2-5.0 |
| shared w1, NVFP4 K 3072 (256 x 128) | 28 | 33 | 0.2-8.0 | 4.0 | 2.2-4.0 |
| router, BF16 (32 x 256) | 36 | 21 | 0-2 | 23.0 | 1.0-2.0 |
| latent down, K8 (48 x 256) | 29 | 18 | 0-2.9 | 12.7 | 1.0-2.9 |
| shared w2, NVFP4 K 1536 (96 x 128) | 32 | 11 | 0-4 | 9.1 | 1.1-4.0 |
| latent up, K8 K 768 (48 x 256) | 29 | 10 | 0-2.7 | 19.3 | 1.0-2.7 |
| sparse parts sum (30 x 256) | 28 | 1 | 0-5 | 33 | 1-5 |

The big products (GDP input, routed w1, the head screen) have many CTAs per SM and run at the memory's speed
(GDP input 32 MB in 114 us, the head screen 454 MB in 1.65 ms); their uneven counts per SM are the hardware's dynamic
scheduling evening out the work. The small grids do pile up: a 48-CTA product on 29-35 SMs, the router's 32 CTAs on
25, sparse w2's 80 on 23. At 8 x 1 the same picture, with routed w1 (3,840 CTAs) and sparse w2 (480) large enough
to fill every SM.

**What was tried** (all the same bits: only where a CTA runs, or an L2 prefetch, changes). nano_rows `--place-ab`
runs A and B alternating step by step (A B B A A B ..., 30 steps each, each with its own graphs through
`Forward::graph_tag`), because block A B B A runs in this session drifted by up to 2 ms within a minute; ms are
medians, "pairs" the median of the B - A differences of neighbouring steps:

| change | 1 x 1 | 1 x 2 | 8 x 1 |
|---|---|---|---|
| every product grid of at most 48 CTAs capped at one CTA per SM by shared-memory padding | +1.32 % (pairs +0.16 ms) | | -1.02 % (noise) |
| the same for grids up to 96 CTAs, at most 2 per SM (block A B B A) | +1.25 % | | -0.58 % |
| grids of at most 48 CTAs one per SM by their named barriers (ProdLaunch::sm = 1: no padding, no change of the L1 / shared split) | +1.23 % (+0.14 ms) | | +0.39 % |
| larger product grids cut to 48 x 4 persistent CTAs, at most 4 per SM (the lab's form) | +0.88 % (+0.16 ms) | | +0.89 % |
| sparse w2 and its parts sum spread (at most ceil(grid / 48) per SM, grids up to 96) | -0.45 / -0.57 % (-0.05 / -0.07 ms) | -0.94 % (0.00) | -0.60 / -1.08 % |
| L2 prefetch of each warp's rest of its first tile before the PDL wait, at most 32 KB | -0.69 % (-0.06 ms) | -1.85 % (-0.15 ms) | -1.49 % (pairs -0.66, noise) |
| both, prefetch at most 16 KB | -0.54 % (-0.05 ms) | -1.23 % (-0.15 ms) | (noise) |
| both, at most 32 KB (kept) | -1.14 % (-0.13 ms) | -2.89 % (-0.24 ms) | (noise) |
| both, at most 64 KB | -1.05 % (-0.17 ms) | -1.40 % (-0.33 ms) | (noise) |
| weights read evict-first in L2 (`createpolicy` + `L2::cache_hint` in ptx::ldw; separate builds, mk ef ef mk) | 13.10 -> 13.46 ms (+2.7 %) | | 28.24 -> 28.10 (noise) |

Capping the products' CTAs per SM, which paid in the lab's plain chain of products, is slower here: a capped CTA
waits for an SM of its own instead of starting on a busy one (latent up: 22 of 48 CTAs started within 2 us before,
4 after; its work 10 -> 21 us), and the shared expert's products run on the second graph branch beside the routed
ones, so a padded CTA of one branch also keeps the other's out. Padding also moves the L1 / shared memory split, but
the barrier cap, which does not, lost as much. The 8 x 1 column moves by up to 0.6 ms between neighbouring steps
in this session, so no change there is claimed.

**Kept** (`src/kern/prod/place.cuh`; both read once, for A B runs of one binary):

- **L2 prefetch before the PDL wait** (`NIBBLER_PREFETCH`, bytes per warp, default 32768, 0 = off): prodcore::run
  and k8core::run (the Dense and Dense8 policies of prod.cu and k8.cu, so every block linear, the head screen and the
  router) issue `cp.async.bulk.prefetch.L2` for the rest of the warp's K-chain of its first tile (past the two units
  it loads itself) and, for a CTA with more items, of its next tiles, before griddepcontrol.wait; the loads after the
  wait then find those bytes in L2.
- **Sparse w2 spread** (`NIBBLER_PLACE_SPARSE`, default 2, 0 = off): sparse w2 and its parts sum, when their grid
  has at most 2 x 48 CTAs (one row: 80 and 30), get at most ceil(grid / 48) CTAs per SM by padding their dynamic
  shared memory. The padding is found by the occupancy queries at create (`experts_w2_place_warm`), not inside a
  graph capture, and the kernel's shared memory attribute is only ever raised: lowering it for the k = 2 size made
  the k = 1 launches of a later step fail ("invalid argument", found by nano_engine_test with MTP).

Bits with both on: `nano_long --n 8192 --trunk8 1` streams digest 27a0274971d0140f, `nano_golden --trunk8 1 --head8 1
--mtp 1 --mtp-hot 32768 --timed 24` b25dc85aa103ae58 (streams and logits 7f323aff548fb947; the graph gives the bits
of the launches one by one; 40 greedy tokens as the reference), `nano_engine_test --copy 16 --mtp 1 --mtp-hot 32768
--moe-sparse 1 --prompt-moe4 1` PASS.

Kept against off, the same binary (`nano_rows --place-ab 0,0`: the defaults alternating step by step with both off,
40 steps each):

| shape | kept, ms | off, ms | difference | pairs (off - kept) |
|---|---|---|---|---|
| 1 x 1 | 12.731 | 12.887 | -1.2 % | 0.174 ms |
| 1 x 2 | 14.781 | 15.007 | -1.5 % | 0.191 ms |
| 1 x 4 | 18.594 | 18.681 | -0.5 % | 0.124 ms |
| 8 x 1 | 25.038 | 25.251 | -0.8 % | -0.549 ms (noise) |

The server (the -Best arguments through tools\gpu.ps1 on port 8097, one binary: A = `NIBBLER_PREFETCH=0
NIBBLER_PLACE_SPARSE=0`, B = the defaults; the app's three new-code and three rewrite tests by tools/appbench.py,
seed 42, no thinking; tok/s):

| run | C++ new | C# new | JS new | C++ rewrite | C# rewrite | JS rewrite | mean of 6 |
|---|---|---|---|---|---|---|---|
| 1 A | 104.2 | 104.7 | 104.8 | 292.1 | 210.2 | 238.6 | 175.8 |
| 2 B | 103.1 | 102.4 | 99.5 | 301.8 | 200.5 | 247.9 | 175.9 |
| 3 B | 104.0 | 104.2 | 107.1 | 306.7 | 219.7 | 252.3 | 182.3 |
| 4 A | 101.6 | 98.8 | 107.4 | 308.0 | 214.4 | 241.3 | 178.6 |

Mean of the six 177.2 -> 179.1 (+1.1 %), new code 103.6 -> 103.4, rewrites 250.8 -> 254.8: within the runs' spread
(the same form moves by up to 8 tok/s between runs), so the server shows no gain beyond the noise; the 0.13-0.19 ms
per step at one and two rows would be +1-1.5 % on new code.

Persisting L2 lines are allowed under WDDM (`nano_rows --l2probe 1`): L2 24,576 KiB, at most 18,432 KiB persisting,
access windows up to 131,072 KiB, and cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 18 MiB) succeeds. Not used
yet (lever 5).

## Stream reads and writes, GDP prompt kernel (2026-12-18)

Every write of the three streams also does the reads that follow it (`k::write_read`): the mixer write the FFN read
(before an MoE block's routed branch now, which only reads the shortcut rows), the FFN write the next block's mixer
read and, before an MoE block, its shortcut read, or the final read. The reads take the new bf16 values from registers
with `read`'s element map and sums, so the bits are the same and R [3][3072] is read once instead of up to three times.
Only the first block's reads stay on their own (`k::reads`, both in one pass). GDP prompt chunks run kern/gdp's split
kernel (two SMs per head, same bits; kern/gdp README). `NIBBLER_NANO_RWFUSE=0` and `NIBBLER_GDP_SPLIT=0` (read once)
bring back the separate kernels and the one-CTA GDP kernel, for A B runs of one binary.

Measured (8,192 tokens of code, chunk 4,096, trunk8, one binary, env off against on). `nano_long --blocks 40 --n 8192
--k 4`, section C, A B B A: 1,890 / 2,117 / 2,057 / 1,962 ms (3,923 -> 4,251 tok/s on the means, +8 %); all 72 sublayers the
same bits at all positions, C and D the same bits, the streams digest the same in both forms. nsys (`nano_run`, 2
chunks): GDP core 4,092 -> 2,436 us per 4,096-row chunk and layer (0.60 us per token); reads and writes 230 -> 163 ms
(346 -> 146 launches; 225-241 GB/s, at DRAM speed). Decode unchanged (`nano_run --n 160`, round median 26.29 / 26.40
/ 23.95 / 23.98 ms, old new new old; the same 160 tokens).

## Conversation cache (option `cache`, on)

Coding agents send the whole conversation again every turn. After a request a slot keeps what it was fed (the prompt
and every written token but the last); a new request goes to the free slot it shares the longest usable prefix with
(else an empty slot, else the least recently used; only with the same `cache_salt`) and reads only the rest:

- from the slot's own position when the prompt continues all of its tokens (no copy at all);
- else from the latest snapshot at or before the first differing token (and before the prompt's last token). KV and
  indexer entries below it are used as they are; the recurrent part comes from the snapshot: the GDP state of all 32
  layers (S and conv history, 28.4 MB) and with MTP the trunk's h of the last position (6 KiB), so the MTP head's
  own cache follows too.

Snapshots (`snapshots` per slot, default 2, 0..8; 28.4 MB each, 227 MB for 4 slots): where a prompt's last chunk
begins (a prompt that leaves the cached one inside that chunk, or repeats it, reads one chunk), and with
`snap_stride` (server setting snap_stride; default off, start-nano.ps1 -Best 8,192) every that many tokens of a read
and where a prompt leaves the slot's cached tokens (below, "Snapshots along long reads"). When they are all taken the
lowest one (the conversation's first) stays and of the others the one whose neighbours lie closest together is
replaced, so they stay spread over the conversation (with 2 per slot: the newer one, as before). A snapshot or a
restore copies 28.4 MB on the GPU (0.25 / 0.29 ms, nano_long section D).

The reused part has the bits of a fresh read (every row has the bits it has alone, the GDP state is the same after
any split of the rows), so the tokens are the same: nano_cache_test checks continued, diverging, repeated and salted
prompts against an engine with the cache off, and with `--mtp` that the head's drafts are those of a fresh read too.
Finish::cached_tokens, Progress::cached and SlotStatus::reused report the cached tokens. With MTP, a round keeps rows
only up to the request's last token, so the slot holds exactly the tokens of its history.

## Snapshots along long reads (lever 32, pr-nano-l32, 2026-12-20)

The case: a new question about a long document the slot has read (the same document, another question after it), or
the conversation edited part way. Before, a slot kept 2 snapshots (the first and the newest), taken where each prompt's
last chunk began; `snap_stride` existed but its snapshots replaced each other. So a second question re-read from the
last chunk start (up to 8,191 tokens of the document again, every time), and an edit before that point re-read
everything. What engine.cpp does now (the Qwen engine's way, src/engine README "Snapshots along long reads"):

- **Stride points** every `snap_stride` tokens after the last cut: the read's start (position 0 or the snapshot it
  resumed from) or the fork point. From position 0 these are the absolute multiples as before; a read that resumed at
  an odd position is no longer cut into an extra short chunk to reach the next multiple. With the stride a multiple of
  the prompt chunk (8,192: both chunk sizes), the points are chunk ends the read has anyway: the same chunks.
- **Fork point** (with `snap_stride`): where the prompt leaves the slot's cached tokens, when that lies at least an
  eighth of the stride past where the read starts (1,024 at 8,192, the Qwen engine's kForkMin; at least 16) and before
  the prompt's last token. The read is cut there and keeps a snapshot, so the next prompt that shares it (a third
  question) resumes exactly there. The cut costs one chunk boundary (the experts' weights read once more), not bits:
  every row has the bits it has alone.
- **Thinning**: when all of a slot's snapshots are taken, the lowest stays and of the others the one whose neighbours
  (the new position counted) lie closest together is replaced (of equal gaps the lowest): the kept ones stay spread
  over the conversation instead of crowding at its end. With 2 per slot that is the newer one, as before.
- **start-nano.ps1 -Best**: 3 snapshots per slot (`-Snapshots`, `--snapshots`) and `snap_stride` 8,192. The engine's
  and server's defaults stay 2 and off (stride off: the same reads, snapshots and memory as before).

**Memory.** One snapshot is 28.4 MB (the GDP state of 32 layers, 887,808 bytes each, and with MTP the trunk's last h, 6 KiB),
per slot: one more per slot at 8 slots is 227 MB (0.21 GiB), 4,781 tokens per slot at -Best's 5,940 bytes per token
and slot, more than one of the fit's 4,096-token steps (0.18 GiB). The fitted context depends on the GPU memory free at
the start (62.46-62.81 GiB in these runs). Computed from the start lines (weights with the load's staging 51.88 GiB;
the forward pass at 147,456 with 2 snapshots 10.06 GiB; 0.5 GiB kept free) and measured:

| snapshots per slot | their memory (8 slots) | context at 62.57 GiB free (lever 30's start) | measured (GiB free at the start) |
|---|---|---|---|
| 2 (before) | 0.42 GiB | 147,456 | 147,456 (62.57, 62.55) |
| 3 (-Best now) | 0.64 GiB | 143,360 (-4,096, -2.8 %) | 147,456 (62.73) |
| 4 | 0.85 GiB | 139,264 (-8,192) | 143,360 (62.80), 135,168 (62.46) |
| 8 | 1.69 GiB | 118,784 (-28,672) | |

3 per slot keeps a middle snapshot beside the first and the newest (the fork point or the last stride point) at the
cost of one 4,096-token step (none when the start has 0.08 GiB more free); 4 helps only on documents with more than
three stride points and costs two or three steps. 2 per slot with the stride costs nothing and still gives the fork
point (below): `-Snapshots 2` for the full context.

**Measured** (`tests/nano/doc_cache_real.py`, port 8097, -Best's other options and `--ctx 262144`, one server per
column; a system prompt + 29,182 tokens of this repo's sources + a question, thinking off, 16 greedy tokens; "read" =
prompt tokens read again, ms = the engine's prompt_ms, which is the time to the first token less the HTTP round trip;
client time = the whole request with its 16 tokens):

| request | before: 2, stride off | 2 + stride 8,192 | 3 + stride (-Best) | 4 + stride |
|---|---|---|---|---|
| 1 doc + A (cold) | 29,182 / 5,605 ms | 29,182 / 6,434 | 29,182 / 7,257 | 29,182 / 7,062 |
| 2 new conversation, doc + B | 4,600 / 1,040 (client 1,204) | 4,600 / 1,126 | 4,600 / 1,135 | 4,600 / 1,113 |
| 3 new conversation, doc + C | 4,600 / 1,043 (client 1,201) | **9 / 49** (client 187) | **9 / 45** (184) | **9 / 45** (186) |
| 4 doc with a line added at 80 % + B | 29,186 / 5,791 (client 5,946) | 20,994 / 4,756 | **12,802 / 2,903** (3,060) | 12,802 / 2,857 |
| 5 a line added at 50 % + A | 29,192 / 5,576 (client 5,713) | 21,000 / 4,713 | 21,000 / 4,845 | 21,000 / 4,661 |

Request 2 still reads from the last stride point (24,576: the document's end is not known before request 2 shows it);
it takes the fork point at 29,167, so request 3 and every further question about the document read 9 tokens: 45 ms
instead of 1,043 (23x), 184 ms instead of 1,201 for the client. The edit at 80 % (23.3K) resumes from the middle
snapshot at 16,384 with 3 per slot (2.0x faster than before, 1.6x faster than with 2), from the first one at 8,192 with
2. Request 5 shares only up to the 50 % point with request 4's conversation, which took the slot (one conversation per
slot; lever 31's shared pool would keep both), and resumes from 8,192. (The before column ran requests 4 and 5 in the
other order; with the only snapshot at 24,576 both read everything in either order.)

**Exactness.** In every run each resumed reply (requests 2 to 5: the thinking text and the answer, 16 greedy tokens)
equals the same prompt read cold (a cache_salt each): 4 of 4 in every column, also with the fork and the mid-read
snapshots. `nano_cache_test` has a section for it (truncated model, 4 snapshots, stride 32, a 150-id document): a new
question resumes from the stride snapshot at 96 and keeps the fork point 150, the next question resumes at 150, an edit
at 70 resumes from the mid-read snapshot at 64 (the spread thinning kept it; root + newest would have kept 32), an edit
at 120 after that from 96 with a fork at 120; every reply equals a fresh read without cache, with `--mtp 1` the head's
drafts too. PASS 31 checks (44 with `--mtp 1`).

**Cost of a read.** With the stride at 8,192 the chunks are the same; the snapshots cost 0.25 ms per 8,192 tokens
(nano_long section D), about 0.02 % of a chunk's 1.5 s. The cold reads in the table drift between server sessions (5.3-7.8 s
for the same 29K read over the back-to-back runs: heat), and the stride is a start option, so no A B B A within one
session was run; the first stride run right after the before run read its five cold prompts in 5,315 / 5,642 / 5,685 /
5,811 ms (one line lost) against 5,605 / 6,107 / 6,190 / 6,049 / 6,122 before. No cost is claimed and none is expected.
The fork cut adds one chunk boundary to request 2 (4,591 + 9 rows instead of 4,600): 949-1,135 ms against 1,040-1,043,
within the drift.

**Not done.** A snapshot inside a chunk (the Qwen engine saves the GDN state of a chunk's row in the chunk kernel) would
let request 2 resume nearer the document's end; it needs the forward pass (forward.*, kern/gdp), outside this lever.
Checked: nano_cache_test PASS (also `--mtp 1`), nano_engine_test `--copy 16 --mtp 1 --mtp-hot 32768 --moe-sparse 1
--prompt-moe4 1` PASS, `nano_long --n 8192 --trunk8 1` streams digest 27a0274971d0140f, server_tests 3,641 checks PASS.

## Options (default off)

- Diagnostics, environment: `NIBBLER_NANO_STEPLOG=<file>` (a line per round, see "The dips with several requests at
  once"); `NIBBLER_THINK_CONTROL=0` (the thinking ended by the server's second pass instead of the engine);
  `NIBBLER_NANO_COPY_RULE=double` (copy widths by the earlier doubling rule instead of the cost model).

- `prompt_chunk` (server `--prompt-chunk N`, start-nano.ps1 `-PromptChunk N`; 1..16,384): prompt rows per pass.
  Default 0 = auto: 8,192 when the context asked for still fits with its work memory, else 4,096 (see "Prompt chunks
  of 8,192 rows").
- `prompt_budget` (server `--prompt-budget N`, start-nano.ps1 `-PromptBudget N`; default 0 = off): while any slot
  writes, a reading slot's chunk per round is at most N rows, so a long prompt joining does not hold the writers for a
  whole chunk (about 0.9 s at 4,096). The values are the same (a row's bits do not depend on where chunks are cut);
  the joiner reads slower (shorter chunks: more fixed cost per row). Not measured yet.

- `trunk8`, `head8`: the block linears / the output head as K8 int8 rows (half the bytes).
- `trunk4` (server `--trunk4 [groups]`, start-nano.ps1 `-Trunk4 [-Trunk4Groups ..]`): block linears as NVFP4, see below;
  `--trunk4-skip BLOCKS` (`-Trunk4Skip`) leaves blocks out, `--trunk4-file PATH` (`-Trunk4File`) takes calibrated values.
- `prompt_a8` (with `trunk8`; server `--prompt-a8 [1|2]`, start-nano.ps1 `-Trunk8 -PromptA8 [-PromptA8Form 2]`): prompt
  chunks run the K8 block linears on int8 activation rows, see below.
- `prompt_moe4` (server `--prompt-moe4`, start-nano.ps1 `-PromptMoe4`): prompt chunks run the routed experts on
  activations as two NVFP4 terms (FP4 tensor cores), see below.
- `prompt_t4x2` (with `trunk4`, nothing without it; server `--prompt-t4x2`, start-nano.ps1 `-Trunk4 -PromptT4x2`,
  nano_golden / nano_long `--prompt-t4x2 1`, nano_run `--prompt-t4x2`): prompt chunks run the NVFP4 block linears on
  activations as two NVFP4 terms (FP4 tensor cores) instead of f16 rows, see below.
- `mtp` (0..3, server `--mtp N`): MTP speculative rounds of N drafts. Acceptance compares each draft with the token
  chosen exactly as without drafts, so the tokens never change; only the speed does.
- `mtp_hot` (server `--mtp-hot K`, with `mtp`): the drafts' logits only over K hot token ids, argmax over that subset.
  The ids: `hot_vocab.inc` (tests/nano/hot_out.py: ids ranked by count in the model's own answers to
  tests/nano/hot_prompts_build.txt, then `hot_vocab_text.inc`, tests/nano/hot_vocab.py's ranking of this repo's
  public text), then ascending ids (the 1,000 specials first); see "MTP drafts: the MTP block in 4 bits, hot ids from
  the model's output". `NIBBLER_NANO_HOT_ORDER=<file>` (int32 ids) replaces the ranking, for A B runs. Verification
  stays on the whole head, so the tokens stay the same; a draft outside the subset is simply lost.

  **A second copy of weights.** The head rows of the hot ids are gathered once at start into a matrix of their own:
  32,768 rows are 1/8 of the head, 0.19 GiB BF16 (0.09 GiB as K8 with `head8`). This breaks the one-copy rule on
  purpose: it is a derived, draft-only table, and drafting reads it instead of the whole 1.5 GiB head per draft step.
  Measured on a 10-block slice with the head (2026-12-18): a draft step 6.51 ms with the whole head, 1.52 ms over
  32,768 hot ids; the hot logits have the bits of the whole head's at those ids (nano_golden `--mtp-hot`).
- `copy` (2..32, server `--copy N`, start-nano.ps1 `-Copy N`, nano_engine_test / nano_copy_test `--copy N`): up to N
  drafts copied from where the output repeats the prompt or itself, verified in one step; see "Copy drafts" below.
- `moe_sparse` (server `--moe-sparse`, start-nano.ps1 `-MoeSparse`): routed w2 stored unit-major, decode reads only
  the hidden units its pairs use (88 % of h is zero); with prompt_moe4 the prompt's w1 and w2 run on A4 rows (the
  bits of prompt_moe4 without moe_sparse; `NIBBLER_NANO_W2A4=0`: h f16 and w2 on f16 tiles, the form before). See
  "Rows of a decode step".
- `head_screen` (with `head8`; server `--head-screen [C]`, start-nano.ps1 `-Head8 -HeadScreen [-HeadScreenIds C]`,
  nano_run / nano_golden `--head-screen C`): decode and verify rows scored by an NVFP4 screen of the head, the ids a
  proven bound cannot rule out rescored exactly; the same tokens as the full head. See below.

## MTP trees (tried 2026-12-18, not kept)

With sampling (T 1, min_p 0.005) the chain often loses its first draft. A tree adds the head's second choice a1 for
d1 (and a2 .., its argmax continuation) as more rows of the same verify pass: the window [x, d1 .. dN, a1 .. aA]. Every
row chooses its token exactly as without drafts; the round keeps row 0, then the branch whose first draft equals row
0's token, while its drafts equal the tokens chosen. So the tokens stay those of plain decoding. Built as the option
`mtp_tree` = A (server `--mtp-tree`, nano_run / nano_golden / nano_long / nano_engine_test / nano_cache_test flags),
then taken out again: the patch (15 files, about 540 lines) is kept outside the repo.

- GDP (recurrent): W = 1 + N + A banks per slot, row j's state to bank (b + 1 + j) mod W. The chain runs as kern/gdp's
  window launch (rows 0 .. N), then a second window launch runs the alternative's rows from the state row 0 left in its
  bank. No kernel change, one more launch per GDP layer; accept() keeps the bank of the last kept row of either branch.
- DSA (attention): siblings share positions, so each layer runs twice. First x and the alternative's rows (the
  chain's rows skipped, pos -1), whose KV and indexer-key entries a small kernel then copies aside; then x and the
  chain over the same positions. An accept on the alternative copies its entries back (all 8 layers, one launch). The
  MTP head's deeper draft pass runs an alternative row the same way (no copy: the head's cache is rewritten from the
  trunk's rows after the accept).
- Drafts: the head's first pass takes its top 2 (a top-2 argmax kernel); a2 .. need one more row in the deeper passes.
  After an accept on the alternative, the head's pending rows are x's row, then the kept alternative rows.

Expected costs: about 0.3 ms for the extra launches; per extra row the measured cost of a window row (~0.8 ms) plus
its experts. The tree pays if the alternative brings more tokens per round than its rows cost in round time.

Exactness (all PASS): nano_golden on blocks 0..3 with the heads, oracle drafts alternating between the branches
(alternative taken in 15 rounds); nano_long (6,000-token prompt, indexer path; 7 rounds); nano_engine_test and
nano_cache_test (3 slots, oracle on both branches); the whole model (trunk8, head8, mtp_hot 32768; code and prose
prompts, 400 tokens, sampled T 1 min_p 0.005 seed 42 and greedy). All 36 tree generations of 14 loads gave the tokens
of the run without drafts.

Measured on the whole model, the same flags, one slot (nano_run, a load per case, the shapes interleaved A B .. B A).
Round time by window, median ms, from runs while the GPU was cool:

| window | round (draft + verify) |
| --- | --- |
| chain 1 [x, d1] | 25.6 (1.0 + 24.6) |
| chain 2 [x, d1, d2] (today's --mtp 2) | 30.0 (1.9 + 28.1) |
| tree 1+1 [x, d1, a1] | 29.3 (1.0 + 28.3) |
| chain 3 [x, d1, d2, d3] | 34.5 (2.7 + 31.7) |
| tree 2+1 [x, d1, d2, a1] | 33.6 (1.9 + 31.7) |
| tree 2+2 [x, d1, d2, a1, a2] | 37.4 (2.0 + 35.3) |

A fourth row costs 3.6-3.7 ms, as a chain row (verify 31.72 ms) or a tree row (31.64) alike: the tree's own
launches cost nothing measurable there (0.2-0.5 ms at three rows). The price of a row is its own 10 experts in each of
the 28 MoE layers (up to 1 GB of NVFP4 weights per row), not the dense products.

Tokens per round (the same in every run) and tok/s = tokens per round / round time above:

| request | chain 1 | chain 2 | tree 1+1 | tree 2+1 | tree 2+2 |
| --- | --- | --- | --- | --- | --- |
| code, sampled | 1.535 (60.1) | 1.765 (58.9) | 1.642 (56.0) | 1.900 (56.5) | 1.918 (51.3) |
| prose, sampled | 1.376 (53.8) | 1.511 (50.4) | 1.483 (50.6) | 1.615 (48.0) | 1.642 (43.9) |
| code, greedy | 1.583 (61.9) | 1.864 (62.2) | 1.720 (58.7) | 2.025 (60.2) | - |
| prose, greedy | 1.472 (57.6) | 1.669 (55.7) | 1.656 (56.5) | 1.822 (54.2) | - |

Measured tok/s, chain 2 against the tree in one load, A B B A: code sampled 2+1 55.99 / 56.10 against 58.46 / 58.53;
prose sampled 2+1 45.45 / 46.04 against 48.36 / 46.22; code sampled 2+2 51.07 / 51.23 against 58.38 / 53.78; prose
sampled 2+2 43.73 / 43.86 against 49.92 / 49.75; code greedy 2+1 59.48 / 59.92 against 61.52 / 61.19; prose greedy
2+1 53.67 / 54.08 against 55.07 / 53.79. Within a load the later runs were up to 15 % slower when the GPU heated up,
hence the table from the cool round times and the tokens per round.

The alternative was taken in 9-16 % of rounds (code sampled 27 of 210, prose sampled 21 of 247, greedy 31-36 of about
200). A row pays only if it adds more than about 0.2 tokens per round (3.7 ms of a 30 ms round that keeps 1.8
tokens), so every shape loses to the best chain. Even a perfect predictor that offered the alternative only in the
rounds that take it would gain at most 6-7 % (the tree's tokens per round at the chain's cost plus 3.7 ms in 13-16 %
of the rounds). 1+1 beats chain 2 on prose only because it saves the second draft pass; chain 1 beats both there.

Side finding, not checked on the app's tests: on these two prompts one draft (`--mtp 1`) is as fast as two or faster
(stable A B B A, prose greedy: 57.09 / 56.72 against 54.79 / 54.90 tok/s). nano_run `--runs 2,1,1,2 --cand`
compares draft depths that way: one load, each run's tokens checked against the run without drafts.

## Int8 prompt rows (option `prompt_a8`, default off, 2026-12-18)

With `trunk8`, the K8 products of prompt chunks ran as int8 tiles expanded to bf16 for f16-rate mma (62-69 TFLOPS at
4,094 rows). `prompt_a8` quantizes their activation rows to int8 and runs kern/prod's W8A8 tiles (int8 x int8 mma,
int32 sums; Qwen's "8-bit prompt path"): `prompt_a8 = 1` one scale per row (`prod8a8_rows`), `2` a power-of-two scale
per 32 values (`prod8g_rows`, an int8 mma per group and an f32 fma). Covered: GDP fused input and wo, DSA fused input
and wo, dense w1 / w2, shared w1 / w2, latent up. Not: latent down (quantizing its 3,072-wide input costs what the
int8 tiles save on its 768 rows: 316 us against 178 + 141), the router gate and the indexer (BF16), the head, decode
steps and the MTP head (their bits stay). Each covered product has an input of its own, so one quantization each:
kern/prod's one-pass warp-per-row kernel (K = 768, 1,536 and 3,072 added for these widths), and for dense / shared
w2 inside the squared ReLU (`a8.h`: one pass over the f32 hidden writes codes and scales, no bf16 rows; the same codes
as the separate pass, `nano_long --a8-fused 0` gives the same streams digest in both forms). Work memory: codes
[chunk][4096] and scales (16.8 MB + 6.3 MB at chunk 4,096; w2's codes go to the bf16 buffer they replace).

Bits: every row still has the bits it has alone (exact int32 sums; the group form keeps the matrix's K-plan), so the
chunk split and the conversation cache's reuse do not change a value; prompt rows no longer have decode's bits. Option
off: the same bits as before (nano_golden digest equal to a build without this code).

Measured 2026-12-18 (nsys, blocks 0..11, code ids, 4,094-row chunks, median us per product; K8 = the option off):

| product | K8 | row (1) | groups (2) |
| --- | ---: | ---: | ---: |
| GDP input 18528 x 3072 | 6,788 | 3,930-4,148 | 4,973 |
| GDP wo 3072 x 1536 | 620 | 376-400 | 497 |
| DSA input 4608 x 3072 | 1,533 | 938-999 | 1,202 |
| DSA wo 3072 x 4096 | 1,565 | 872-903 | 1,073 |
| dense w1 12288 x 3072 / w2 3072 x 12288 | 4,391 / 5,074 | 2,551-2,691 / 2,881-2,915 | 3,263 / 3,474 |
| shared w1 4096 x 3072 / w2 3072 x 4096 | 1,595 / 1,557 | 931-976 / 847-873 | 1,161 / 1,053 |
| latent up 3072 x 768 | 377 | 286-288 | 329 |

Row scales reach 100-122 TOPS (GDP input 119), groups about 20 % less. The quantization passes: 126 us at K = 3,072,
50 at 1,536, 201 at 4,096 (DSA wo), 14 at 768; the squared ReLU with codes 315 us (shared) and 979 (dense) against
422 and 1,317 for the bf16 one. Reading 8,192 tokens of code (`nano_long --blocks 40 --n 8192 --k 4 --chunk 4096
--trunk8 1`, section C, one binary, order off, 1, 2, 2, 1, off): off 3,961 / 3,677 tok/s, row 4,838 / 4,458 (+22 % /
+21 % against the adjacent off runs), groups 4,201 / 4,346 (+12 % on the off mean). Decode steps unchanged.

Numerics. `nano_long` (the int8 prompt's last 4 rows against decode steps of the same positions): top-1 the same at 4
of 4 positions in both forms; the streams 3.9 % (row) / 1.9 % (groups) apart after the last sublayer, at most 9.5 %
(row, sublayer 37) / 3.4 % (groups, sublayer 35). `nano_golden` (22-token prompt against the BF16 reference, trunk8 head8):

| prompt_a8 | final hidden rel. L2 | top-1 | router sets equal | greedy = reference | nano_golden |
| --- | --- | --- | --- | --- | --- |
| off | 4.10 % | 21/22 | 521/616 | 40/40 | PASS |
| 1 (row) | 7.02 % | 20/22 | 387/616 | 40/40 | FAIL (streams 5.9 % at sublayer 71, bound 5 %) |
| 2 (groups) | 4.16 % | 21/22 | 498/616 | 40/40 | PASS |

Tried and not kept: other tile shapes for these matrices (shapes 3, 5, 6, 7 within the noise of the default 4; 1
slower but for dense w2); groups for every product but the GDP input, rows there (final hidden 5.44 %, router 483/616:
between the two, not worth a third form).

## Two-term FP4 prompt experts (option `prompt_moe4`, default off, 2026-12-18)

Where a prompt chunk's time goes (nsys, `nano_long --blocks 40 --n 8192 --k 4 --chunk 4096 --trunk8 1 --prompt-a8 2`,
code ids, per 4,096-row chunk, GPU in a slow state: 1,353 ms of kernels per chunk): K8 trunk products (int8 tiles)
36.1 % (GDP input alone 20.5 %), routed experts 35.2 %, GDP core 9.1 %, DSA and indexer 6.8 %, stream reads and writes
6.7 %, int8 quantization and squared ReLU 2.4 % (the separate quantization passes about 17 ms, 1.3 %), MoE glue 1.4 %,
latent down 1.2 %, router 0.8 %. At 32K tokens: trunk 35.6 %, experts 35.0 %, DSA 9.2 %, GDP 8.8 %.

The routed experts expand the NVFP4 codes to f16 inside the tile and run f16 mma (A16). `prompt_moe4` gives them
activations as two NVFP4 terms instead (Qwen Nibbler's k4x2 form, its src/kern/moe README "A4"): x = term 0 + term 1,
each an E2M1 code per value and an E4M3 scale per 16 values relative to a unit; the expert weights go to
kind::mxf4nvf4 as stored (Nano's MXFP4 becomes NVFP4 with power-of-two scales at load, exactly), one mma per term into
the same accumulator, the unit (and weight_scale_2) multiply the finished sum. Units: x rows amax / 2,688 per row
(2,688 = 6 x 448: the largest block of the row gets the largest scale), h rows the fixed 256 / 2,688 (the clamped
squared ReLU stays below 256, `act.cuh`). The quantizer rounds once per step in f32 and takes the codes from the
hardware conversion (`cvt.rn.satfinite.e2m1x2.f32`, ties to the even code: the same digest as the compare chain it
replaced, which had left the kernel only 3 % faster than A16 instead of 13 %).

- x: `a4x_kernel`, one CTA per row (about 20 us per chunk); rows (864 bytes) and units fit the f16 latent rows' buffer.
- One persistent kernel as the A16 form (`FusedA4T`: FusedT's job list, waits and lag): w1's epilogue writes f16
  sqrelu of its 128 x 32 job into 8 KiB of the CTA's shared memory, then the CTA quantizes it into the slots' A4 rows of
  h (4,608 bytes in the f16 h rows' 8,192); w2 reads them and writes y as bf16 by pair as before. No extra memory.
- Tiles: kern/prod `tile_core.cuh` format `kFP4x2`, 128 x 32, 4 warps of two m16 tiles (16 mma per K step and warp),
  4 stages, 2 steps per barrier, 2 CTAs per SM.

Measured 2026-12-18 (8,192 code tokens, 4,096-row chunks, trunk8, prompt_a8 2; the GPU's clock was capped and drifted
by 10-25 % between runs, so the comparisons below are inside one process):

- The expert kernel, A16 and A4 alternating by MoE layer in one run (nsys medians): 13.92 ms (37.0 TFLOPS of the
  515.4 GFLOP per chunk) against 11.57 ms (44.6 TFLOPS), -17 %; in a cooler run 9.71 ms (53 TFLOPS). The experts'
  bytes alone (1.81 GB per layer) would allow 7.1 ms. 4 warps x 2 tiles against 8 x 1 in one run: 11.09 against
  11.36 ms.
- Per chunk (nsys of `nano_long --speed 1`, the reads alternating A16, A4, A4, A16): experts 307 ms (A4) against 362
  (A16), the other kernels 660 against 662, the sum 967 against 1,023 ms: -5.5 %.
- Reading, `nano_long --speed N` (A B B A reads in one process): 8,192 tokens 4,160 -> 4,253 tok/s (+2.2 %, 6 reads
  each), 32,768 tokens 3,957 -> 4,108 tok/s (+3.8 %, 4 reads each). Separate processes (A B B A of two binaries) did
  not resolve the difference: 8K A 4,301 / 3,868 against B 3,710 / 4,237, 32K A 4,095 / 3,833 against B 4,006 / 3,760.

What limits the kernel (ncu source counters, one launch, the 8 x 1 tile form): 77 % of the stall samples in the main
loop, there 19 % at the stage barrier and 9.5 % waiting for the stage's copies (the loads run only one phase, 2 K
steps, ahead), 15 % fixed-latency waits; 7 % at the w2 jobs' wait for their w1 tiles. The loop and copy code is
about 210 instructions per phase of 16 mma: the kernel is bound by latency and overhead, not by the FP4 math. Tried and not kept: 5 stages (no gain), twice
the lag L between a tile's w1 and w2 jobs (6 % slower).

Numerics (not decode's bits; every row still has the bits it has alone): `nano_long` top-1 the same at 4 of 4
positions, the last sublayer's streams 2.29 % from decode steps at 8K (1.93 % without), 7.3 % at 32K (24 % without:
these 4 positions are noisy); option off: the same streams digest as before (bc400c8cfa8d8863 at 8K), and kern/prod's
`kern_prod_tests rows` passes. `nano_golden` (trunk8 head8 prompt_a8 2):

| prompt_moe4 | final hidden rel. L2 | top-1 | router sets equal | greedy = reference | nano_golden |
| --- | --- | --- | --- | --- | --- |
| off | 4.16 % | 21/22 | 498/616 | 40/40 | PASS |
| on | 4.68 % | 21/22 | 504/616 | 40/40 | PASS |

## NVFP4 block linears (option `trunk4`, default off)

Decode reads every block linear once per step, so its bytes set the step time. `trunk4` stores them as kern/prod K3
(E2M1 codes, an E4M3 scale per 16 values, one f32 scale2 per matrix: 0.5625 bytes a weight against K8's 1 + 4/K),
quantized at load from the BF16 checkpoint (convert.h): scale2 = amax / (6 x 448), per block the E4M3 scale of least
squared error among e4m3(amax16 / 6 / scale2) and its two neighbours, codes rounded to nearest (even on a tie). No
calibration. Groups (weights.h kT4*): `gdp` (fused input, wo), `dsa` (fused input, wo; never the indexer), `dense`,
`shared`, `latent` (down / up), `mtp`; `--trunk4` alone is all of them. trunk4 goes before trunk8: with both, the
groups trunk4 leaves out are K8. The router gate and the indexer stay BF16, the head follows `head8`.

The K3 product reads f16 rows: linear() rounds the BF16 rows into a shared f16 scratch first (kern::prod_round_rows_bh,
f16 of the bf16 value: exact in f16's normal range; one more small kernel per product), except where the producer
writes them (the squared ReLU before dense / shared w2). Every row keeps the bits it has alone (nano_long: prompt
chunks and decode steps the same bits).

Staging (trunk8, head8, trunk4): the BF16 rows of the quantized matrices are read in passes of at most 512 MiB, each
pass followed by the quantization of its matrices, through one staging buffer freed after the load: 0.5 GiB at load
instead of 6.19 GiB for trunk8 (7.7 GiB with head8).

Measured 2026-12-18 (nano_golden, capital-fr, 22 prompt tokens; the whole model with head8; groups left out of trunk4
as K8; decode step = median of 20 graph steps, one session):

| trunk4 | step ms | final hidden rel. L2 | top-1 | router sets equal | greedy = reference |
| --- | --- | --- | --- | --- | --- |
| none (trunk8) | 20.99 | 4.1 % | 21/22 | 521/616 | 40/40 |
| gdp | 19.33 (min 17.96) | 10.8 % | 20/22 | 341/616 | 40/40 |
| gdp,shared | 17.06 | 13.6 % | 18/22 | 290/616 | 29/40 |
| gdp,dense,shared,latent | 16.34 | 17.1 % | 18/22 | 249/616 | 8/40 |
| dsa,dense,shared,latent | 18.88 | 15.6 % | 18/22 | 294/616 | 8/40 |
| all | 15.95 | 18.0 % | 19/22 | 244/616 | 8/40 |

Blocks 0..3 alone (fed the reference's streams): decode step BF16 3.09 ms, trunk8 1.67, trunk4 1.09; streams 6.3 %
from the reference after block 3 (trunk8 0.93 %; nano_golden's bound of 5 % fails), RTN scales 6.8 %. Weights'
relative L2 error 9.5 % RTN, 8.6 % searched (nano_load_check --trunk4: every NVFP4 byte equals a host quantization).
The greedy texts stay fluent and on topic (all groups, 58 tokens to the end of the answer: "...User asks capital
France. Respond Paris. Should be concise. ... Done.[/THINK]The capital of France is Paris."). With MTP (all groups,
`--mtp 2 --timed 20`, A B B A in a second session): step 16.18 / 17.01 ms against trunk8's 24.09 / 21.14; per token
with 2 drafts 14.11 / 14.86 ms against 20.68 / 16.50, drafts kept as with trunk8 (10 of 18), tokens with drafts equal
those without. Tried and dropped: the GDP gate rows (w_decay | w_beta) kept BF16 in a second product (no change: 7.67 vs
7.68 % on blocks 0..3).

## Calibrated NVFP4 block linears (`--trunk4-file`, `--trunk4-skip`, 2026-12-18)

`--trunk4-file <side file>`: every NVFP4 matrix whose tensors are all in the file takes its codes, E4M3 scales and
scale2 from there instead of being rounded at load (weights.cpp plan_side_file; its BF16 rows are then not read; a
fused group's tensors must share one scale2; a matrix only partly there is an error). `--trunk4-skip 0-2,12,38-39`:
those blocks' linears stay as without trunk4 (K8 with trunk8); the MTP head is no block. Both in the server,
start-nano.ps1 (`-Trunk4Skip`, `-Trunk4File`), nano_golden, nano_load_check, nano_long and nano_run.

The side file (D:\Models\nano-w4cal\trunk-nvfp4.safetensors, 1.87 GB, 200 matrices: every GDP / DSA input and wo, dense
w1 / w2, shared w1 / w2, latent down / up; not the MTP head; manifest next to it):

1. Corpus (tools/w4cal/nano_corpus.py): the public Qwen calibration corpus re-encoded for tekken, plain documents as
   `<s>` + text and the conversations through tools/nano/chat_ref.py, in two halves A / B of 260K tokens each (40 %
   plain). D:\Models\nano-w4cal\corpus.
2. Hessians (tests/nano/hess.cpp, nano_hess, through gpu.ps1): the BF16 model's prompt path with Probe::input (forward.h:
   the BF16 rows before each block linear, the probe hook at the linear() call sites), H = X^T X per (layer, input) in
   f32 on the GPU (a wmma kernel over upper 128-tiles, checked against a host sum), 200 of them, 4.6 GB. A and B each
   in 100 s (2.5K tok/s). D:\Models\nano-w4cal\hess\A, \B.
3. Solver (tools/w4cal/nano_w4cal.py): scale2 = amax / 2688 per engine matrix as the engine has it, per 16 values the
   E4M3 scale of least H-diagonal-weighted error among RTN's code -4..+1, then GPTQ under those fixed scales (static act
   order, lazy blocks of 128, damping 0.1 x mean diagonal), the engine's rounding (convert.h). A+B: 272 s on 8 cores.

Proxy, fitted on A, held out on B: tr(D H D^T) / tr(W H W^T) summed per type (relative output error energy).

| type | RTN scales | at load (search) | weighted search | GPTQ |
| --- | --- | --- | --- | --- |
| gdp_in | 0.00068 | 0.00059 | 0.00055 | 0.00031 |
| gdp_wo | 0.00706 | 0.00613 | 0.00417 | 0.00187 |
| dsa_in | 0.00453 | 0.00378 | 0.00352 | 0.00162 |
| dsa_wo | 0.02706 | 0.02231 | 0.02156 | 0.00324 |
| dense_w1 | 0.00236 | 0.00199 | 0.00165 | 0.00076 |
| dense_w2 | 0.00225 | 0.00195 | 0.00138 | 0.00016 |
| sh_w1 | 0.00432 | 0.00359 | 0.00324 | 0.00164 |
| sh_w2 | 0.01142 | 0.00951 | 0.00753 | 0.00225 |
| lat_down | 0.00289 | 0.00243 | 0.00224 | 0.00118 |
| lat_up | 0.01063 | 0.00880 | 0.00835 | 0.00645 |

GPTQ takes 2-14 times less output error than today's rounding at load (the least on lat_up, K = 768); its weights'
own error is larger (9-11 % against 8.6 %, nano_load_check). Per block (mean over its matrices, GPTQ) the ranking is
flat: 0.0031 for the worst (18, 19, 27, 22, 17) to 0.0005 (39); the ends and the dense blocks are the best, not the
worst. Rounded at load the DSA blocks lead (22, 17, 27, 12: dsa_wo).

Whole model (nano_golden, capital-fr, 22 prompt tokens, head8, the rest K8; side file A+B; step = median of 20-30
graph steps; the A B B A row pairs in one session). Greedy: how many of the 40 reference tokens come first unchanged.

| trunk4 | step ms | final hidden at load / cal. | top-1 /22 | router sets /616 | greedy |
| --- | --- | --- | --- | --- | --- |
| none (trunk8) | 20.84 / 22.86 | 4.1 % | 21 | 521 | 40 |
| gdp | (19.33) | 10.8 / 6.4 % | 20 / 22 | 341 / 444 | 40 / 40 |
| dsa | | 7.6 / 4.3 % | 19 / 21 | 452 / 526 | 40 / 40 |
| dense | | 7.1 / 4.7 % | 21 / 21 | 506 / 514 | 25 / 40 |
| shared | | 9.0 / 6.5 % | 20 / 20 | 399 / 472 | 11 / 40 |
| latent | | 9.6 / 8.0 % | 17 / 21 | 385 / 422 | 40 / 40 |
| gdp,dsa | 18.10 / 17.47 | 12.2 / 6.7 % | 20 / 22 | 317 / 444 | 40 / 40 |
| gdp,dsa,dense | 17.15 | - / 7.0 % | 21 | 444 | 7 |
| gdp,shared | 16.64 | - / 8.1 % | 21 | 418 | 7 |
| gdp,dsa,dense,shared | 15.93 | - / 8.7 % | 19 | 420 | 7 |
| gdp,dsa,shared,latent | 16.12 / 16.13 | 16.5 / 10.6 % | 18 / 21 | 256 / 378 | 8 / 5 |
| NemoChonk: that, skip 0-2,12,13,17,25,27,38,39 | 17.20 / 17.58 | 14.9 / 9.6 % | 19 / 21 | 282 / 405 | 8 / 8 |
| that, skip 17-19,22,27 (our proxy's top 5) | 16.85 | - / 10.5 % | 21 | 386 | 5 |
| that, skip 12,17-19,22,23,27-29,36 (top 10) | 18.08 | - / 9.1 % | 21 | 394 | 7 |
| all | 15.79 / 15.86 | 18.0 / 10.9 % | 19 / 20 | 244 / 372 | 8 / 7 |

Calibration takes 17-45 % off the final hidden's error (latent least) and keeps 2-52 % more router sets in every row
(gdp's and all's values at load and gdp's step from the table above, the rest from this session). Greedy equality is
a coin toss here: every divergence looked at is a near tie in the terse thinking text ("I need respond to | simple
question." against "user simple question", "simple question | . I'll" against "capital France Paris."), and the side
file fitted on A alone kept all 40 for gdp,dsa,shared,latent (10.3 %) and for both of our skip sets, while it lost gdp
alone at token 5 (NemoChonk's set: 8 either way). Skipping blocks buys little: 10 blocks less (NemoChonk's or ours)
10.6 -> 9.6 / 9.1 % for 1-2 ms a step. The largest set that keeps all 40 with the A+B file: gdp,dsa (17.5-18.1 ms,
13-16 % less than trunk8; 6.7 %, 22 / 22 top-1); the fastest: all (15.8 ms, 10.9 %, about the error gdp alone had
rounded at load). Sampled (nano_run, temperature 0.7, top-p 0.95, 200 tokens; gdp,dsa and all): a C++ parser request
and a short story, both coherent and on topic in both sets.

## Which groups in 4 bits (KL by group, pr-nano-mix46, 2026-12-20)

nano_kl (tests/nano/kl.cpp; new: `--timed N`, the median of N one-row graph decode steps, and `--trunk4-skip`) against
the BF16 reference dump, 1,473 positions; every row with trunk8 and head8, the groups left out of trunk4 K8, the side
file (A+B) for every group it holds (all but mtp). GiB: bytes per decoded token saved against trunk8 (NVFP4 0.5625
against K8's 1 byte a weight: gdp 1,972 M weights, dsa 214 M, dense 302 M, shared 705 M, latent 132 M). Step: decode
step of one row with the K8 head (no head screen), median (min) of 64; the medians drift 0.5-1.5 ms between processes,
the minimums less. One session, other agents' GPU programs in between.

| trunk4 groups | GiB saved | step ms | mean KL | top-1 |
| --- | --- | --- | --- | --- |
| none (trunk8) | 0 | 21.34 (20.84) | 0.00153 | 98.44 % |
| gdp | 0.80 | 18.77 (18.28) | 0.00555 | 97.22 % |
| dsa | 0.09 | 22.99 (20.54) | 0.00241 | 98.23 % |
| gdp,dsa (the user's set) | 0.89 | 17.64 (17.55) | 0.00624 | 96.81 % |
| gdp,dsa,dense | 1.01 | 17.07 (16.99) | 0.00752 | 96.74 % |
| gdp,dsa,shared | 1.18 | 16.38 (16.31) | 0.00790 | 96.88 % |
| gdp,dsa,latent | 0.94 | 17.34 (17.26) | 0.01043 | 96.74 % |
| **gdp,dsa,dense,shared** | 1.30 | 16.19 (15.85) | 0.00917 | 96.61 % |
| gdp,dense,shared (dsa K8) | 1.21 | 16.26 (16.24) | 0.00925 | 96.81 % |
| gdp,dsa,dense,latent | 1.06 | 18.45 (16.99) | 0.01151 | 96.54 % |
| gdp,dsa,dense,shared,latent | 1.35 | 16.58 (15.91) | 0.01394 | 95.99 % |
| the same, rounded at load (no side file) | 1.35 | 16.17 (15.69) | 0.03007 | 94.91 % |
| gdp,dsa + kv8 | 0.89 | 17.58 (17.53) | 0.00629 | 96.61 % |
| gdp,dsa,dense,shared + kv8 | 1.30 | 15.91 (15.87) | 0.00980 | 96.54 % |

KL added per millisecond a step saved: gdp,dsa 0.0013, shared 0.0013, dense 0.0023, latent 0.014 (0.0042 for 0.3 ms:
lat_up, K = 768, is where GPTQ helped least). dsa costs little either way (0.0009 alone, none measurable on top of
gdp, dense, shared). `mtp` changes no logit of the trunk (KL the same as without it; MTP head rounded at load, not in
the side file): only the draft steps' bytes (about 75 M weights, about 0.1 ms a draft). Measured later in "MTP drafts:
the MTP block in 4 bits, hot ids from the model's output": 0.13-0.16 ms less per draft, the same tokens; in -Best now.

Server, the all-tricks settings (8 slots, trunk8, head8, head screen, side file, prompt_a8 2, prompt_moe4,
prompt_t4x2, mtp 1, mtp-hot 32768, copy 32, kv8, prompt chunk 8192, prompt budget 1024), A = trunk4 gdp,dsa,
B = trunk4 gdp,dsa,dense,shared, A B B A in one session (tok/s, the app's new-code tests and its 1 / 8 at once):

| run | new code C++ / C# / JS (mean) | 1 at once | 8 at once |
| --- | --- | --- | --- |
| A | 83.0 / 82.0 / 82.0 (82.3) | 82.0 | 285.0 |
| B | 86.9 / 85.3 / 87.9 (86.7) | 84.4 | 277.3 |
| B | 85.0 / 85.7 / 87.4 (86.0) | 84.2 | 273.7 |
| A | 80.5 / 78.9 / 74.6 (78.0) | 79.4 | 264.6 |
| mean A / B | 80.2 / 86.4 (+7.7 %) | 80.7 / 84.3 (+4.5 %) | 274.8 / 275.5 (+0.3 %) |

B also fits more context per slot (106,496 -> 114,688 with 8 slots and kv8: 0.4 GiB less weight). A short greedy
request on B (a C function reversing a linked list) answered correctly. At 8 at once the gain is gone: with up to 16
rows a step (8 slots x mtp 1) the K3 product (f16 rows, the rounding pass before it) does not turn its fewer bytes into
time the way one row does; not looked into yet.

A 6-bit format (not built): after gdp,dsa,dense,shared only latent (132 M weights, 0.12 GiB as K8) is left in 8 bits;
6 bits there would save about 0.03 GiB, about 0.1 ms a step (under 1 %). 6 bits would only pay as a quality step for
a 4-bit group (gdp in 6 bits: about 0.4 GiB and 1.6 ms a step more than NVFP4, for at most the 0.004 of KL gdp adds),
which is not fewer bytes.

## Two-term FP4 prompt rows on the NVFP4 trunk (option `prompt_t4x2`, default off, 2026-12-18)

trunk4 left the prompt chunks' NVFP4 block linears on K3 x f16 rows (the codes expanded to f16 in the tile, f16
mma), slower than the int8 tiles trunk8 gets with prompt_a8 2: the calibrated gdp,dsa trunk wrote 13-16 % faster and
read about 9 % slower. `prompt_t4x2` puts them on the FP4 tensor cores, kern/prod `prod_a4_rows` (its README "A4
rows"): the weights as stored, K3's fragment order, against activation rows as two NVFP4 terms with a unit per row
(amax / 2,688), the form prompt_moe4 gives the experts.

- **One copy of every weight.** The prompt path reads the very bytes decode reads (K3 codes in fragment order, E4M3
  block scales, scale2); nothing is converted or stored twice. CUTLASS (third_party/cutlass) was not used: its
  block-scaled GEMMs want their own operand layouts (K-major packed codes, scale factors in its SF atom order), so
  sharing the weights with decode would have needed a new decode kernel or a second copy, and our tiles were not slower
  (140 TFLOPS on GDP in at 4,096 rows, the lab's CUTLASS two-term stand-in about 137 on Qwen's GDN input).
- **Covered:** every NVFP4 block linear of a prompt chunk (GDP / DSA input and wo, dense / shared w1 and w2, latent
  up) but latent down, which stays K3 x f16: 768 outputs of 3,072 are too few for the extra pass to pay
  (kern_prod_tests a4speed at 4,096 rows: 169 us of A4 tiles + 160 us quantization against 286 us). Decode steps and
  the MTP head are unchanged.
- **Rows:** kern/prod's quantization pass (one CTA per row, from the bf16 rows) into [max_chunk] A4 rows of 4,096
  values (4,608 bytes, 18.9 MB at chunk 4,096) and units; in front of a dense / shared w2 the squared ReLU quantizes its
  f32 values itself (a8.h `sqrelu_a4`) into bmid_. The tile shape follows the row count, but every shape gives the same
  bits: a row has the bits it has alone, wherever the chunk was cut. Not decode's bits.
- Only with trunk4; without it the engine says so and runs as before. Groups trunk4 leaves out keep their own path
  (K8, with prompt_a8 on int8 rows).

Measured 2026-12-18. `nano_golden` (capital-fr, 22 prompt tokens: one 22-row chunk on A4 rows; the whole model,
head8, trunk8, trunk4 gdp,dsa with the A+B side file; FAIL from the 5 % stream bound in every row, as in the table
above):

| prompt_t4x2 | prompt_moe4 | final hidden rel. L2 | top-1 | router sets equal | greedy = reference |
| --- | --- | --- | --- | --- | --- |
| off | off | 6.66 % | 22/22 | 444/616 | 40/40 |
| on | off | 6.80 % | 22/22 | 433/616 | 40/40 |
| on | on | 6.81 % | 22/22 | 434/616 | 40/40 |

Reading, `nano_long --blocks 40 --chunk 4096` on 8,192 code ids (repeated to 32,768), one session, four processes in
the order trunk8, trunk4, trunk4, trunk8. trunk8: `--trunk8 1 --prompt-a8 2`, 4 reads. trunk4: the same plus
`--trunk4 gdp,dsa --trunk4-file <A+B side file>`, the three forms alternating inside the process (`--speed-forms`:
0,1,3,3,1,0 and 3,1,0,0,1,3; twice at 8K, once at 32K), so the trunk4 rows compare best with each other:

| tok/s (process 1 / 2, mean) | 8K | 32K |
| --- | --- | --- |
| trunk8, prompt_a8 2 | 3,915 / 3,963, 3,939 | 3,974 / 4,021, 3,998 |
| trunk4 gdp,dsa cal., prompt_a8 2 | 3,637 / 3,832, 3,735 (-5.2 %) | 3,418 / 3,319, 3,369 (-15.7 %) |
| + prompt_t4x2 | 4,384 / 4,484, 4,434 (+12.6 %) | 3,755 / 4,196, 3,976 (-0.6 %) |
| + prompt_t4x2 + prompt_moe4 | 4,603 / 4,690, 4,647 (+18.0 %) | 3,938 / 4,383, 4,161 (+4.1 %) |

Inside the trunk4 processes, against the same process's K3 x f16 reads: prompt_t4x2 +20.5 / +17.0 % at 8K, +9.8 /
+26.4 % at 32K; with prompt_moe4 as well +26.6 / +22.4 % and +15.2 / +32.0 %. The first 32K trunk4 process slowed
down as it ran (its reads fell from 4,109 to 3,398 tok/s; the trunk8 processes' reads stayed within 1-9 %), so its
numbers are the weaker ones. At 32K the trunk's share of a chunk is smaller (the attention grows with the context), so
the gain is too.

Numerics, `nano_long` (the last 4 positions' streams of the last sublayer, prompt path against decode steps; top-1 the
same at 4 of 4 positions in every run):

| | 8K | 32K |
| --- | --- | --- |
| trunk8, prompt_a8 2 | 1.93 % | 24.1 % (noisy positions, as before) |
| trunk4 gdp,dsa cal., prompt_a8 2 | 1.83 % | 2.66 % |
| + prompt_t4x2 | 2.48 % | 3.25 % |
| + prompt_t4x2 + prompt_moe4 | 2.76 % | 3.69 % |

trunk8's streams digest without the options is still bc400c8cfa8d8863 at 8K, with prompt_moe4 30b930e79c43e6a7 as
before the quantizer moved to kern/prod (a4.cuh; the merge build against this one). kern/prod: `kern_prod_tests a4` (the A4
rows and products against host sums, every shape and row count bit-equal) and `a4speed` (each product, README "A4
rows").

## Head screen (option `head_screen`, default off, 2026-12-18)

With `head8` every decode row and every MTP verify row reads the whole K8 head (262,144 x 3,072 int8 codes and row
scales, 0.81 GB): 2.87 ms of a 21-25 ms step (nsys). `head_screen` scores every id with an NVFP4 screen and rescores
exactly only the ids that a proven bound cannot put out of reach; the tokens are those of the full head.

**Layout (one copy of every weight).** The GPU holds the screen: NVFP4 codes in kern/prod's fragment order, an E4M3
scale per 16 values, one f32 scale2 (0.45 GB; quantized at load from the K8 head's values, convert.h's searched
scales), and the bound E_v per id (1 MB). The exact form, the K8 head, moves to pinned mapped host memory
(`load::Where::mapped`); there is no copy of it on the GPU. GPU arena 53.48 -> 53.20 GiB (nano_run, mtp 1), mapped host
+0.75 GiB. Reads from host memory are slower: the whole K8 head takes 6.05 ms there (prod8's access pattern, 134
GB/s; 2.87 ms on the GPU), a gathered row about 40 ns (3 KB in 16-byte pieces of the fragment order).

**Why NVFP4 and not a 2-bit screen.** A public engine (NemoChonk) screens with 2-bit codes per 64 values with an FP16
step and offset (about 250 MB) and rescores every id within 10 nats, at most 512, from an 8-bit head it keeps beside
it: a shortlist checked by audit, not a bound. Under a bound, the screen's error decides. Host study (700 hidden rows
of the code and prose runs below, the exact maximum M over the K8 head; survivors = ids whose upper bound reaches
M - margin; scratch `study.py`, `study2.py`):

| screen, bound | residual norm / row norm | greedy (margin 0): median / p90 / p99 / max | sampled (margin 5.3): median / p90 / p99 / max |
| --- | ---: | --- | --- |
| NVFP4, Cauchy-Schwarz (stored norm per id) | 0.087 | 36 / 399 / 4,347 / 131,750 | 438 / 7,560 / 67,513 / 251,945 |
| NVFP4, bound per weight from the codes alone (half gap x block scale) | | 218 / 4,083 / 50,279 / 107,161 | 4,448 / 75,758 / 229,991 / 251,654 |
| NVFP4, per-weight box with the true residual (needs a residual copy) | | 5 / 25 / 63 / 472 | 28 / 324 / 4,350 / 13,224 |
| 2-bit per 64, Cauchy-Schwarz | 0.344 | 253,443 (median) | 259,196 (median: all) |
| 2-bit per 64, per-weight box with the true residual | | 43,248 (median) | 195,782 (median) |
| K8 high nibble (a one-copy split of the K8 head), Cauchy-Schwarz | 0.161 | 42,229 (median) | 101,840 (median) |

The ids truly within 5.3 nats of the maximum: median 4, p90 19, max 230; the NVFP4 screen's error |y - z| median 0.12,
max 1.9; the exact argmax ranks 0-2 in the screen. A 2-bit screen saves 0.2 GB of reads but under any provable bound it
keeps nearly the whole vocabulary, so nothing is saved; a residual or a second exact copy on the GPU is what makes the
tight box possible, and both break the one-copy rule. So: the NVFP4 screen with one norm per id on the GPU, the exact
K8 rows from host memory.

**The proof** (head_screen.h). z_v is the K8 product, y_v the screen's, x the row (bf16, read as f16 by the screen:
exact within f16's range; subnormals cost < 2e-6 ||w|| and are inside the slack; a value past 65504 or not finite makes
X infinite). Exactly, z*_v - y*_v = r_v . x with r_v = s_v q_v - w4_v, so |z*_v - y*_v| <= ||r_v|| ||x||; each f32 sum
differs from the exact one by at most 1e-3 ||w|| ||x|| (3,072 additions). So |z_v - y_v| <= E_v X with E_v =
||r_v|| + 1e-3 (||w8_v|| + ||w4_v||) (built at load, rounded up) and X = max(1, ||x||) (rounded up). The 4 best screened
ids per row are rescored first; L, the largest of their exact values, is a lower bound of the row's maximum M. Every id
with y_v + E_v X >= L - margin (in double; NaN counts as kept) is rescored with the K8 product on its gathered row and
the head's K-plan: each output depends only on its weight row, x and the plan, so it has the full head's bits. An id
left out has z_v < L - margin <= M - margin and keeps the screen's y_v < L - margin as its logit. Margins: greedy rows
(device argmax, no penalties, no logprobs) 0, so the argmax, ties to the lower id, is the full head's. Sampled rows
with min_p > 0, top_p = 1, no penalties, no logprobs: T (ln(1/min_p) + 2e-3) + 1e-4, which covers the engine's
candidate floor max + T (ln(min_p) - 1e-3) and the host's float min-p test with their f32 rounding, as long as |M| <
1536 (a row with |L| >= 1024 or any upper bound >= 1536 reads the full head). Then the candidates, and the host's
whole-row draw when the candidates overflow, see the same ids with the same values (top-k selects among ids above the
floor alike; top-p would need the sum over all ids and is excluded). Any other row (penalties, logprobs, top_p < 1,
T <= 0 with penalties) has margin -1, and a step with such a row reads the full head.

**Per step.** Inside the decode graph: f16 rows and X, the screen product into the logits rows (1.63 ms), the seeds
(two passes, 13 us), their 16 gathered rows per row and prod8, the survivors into a list per row (22 us), the counts to
a mapped table. After the step's sync: the survivors' K8 rows gathered from host memory in batches of C (the option's
value, default 16,384: 50 MB of work memory), prod8 per piece, scattered into the logits rows, one more sync. A row may
keep 4 C survivors and a step rescore 8 C (about what one full-head read from host memory costs); more, or a row with
none, and the step reads the full head from host memory (6 ms). MTP drafts without `mtp_hot` take the screen's argmax
(a draft only changes the speed): 2.3 ms instead of 3.5 ms. The prompt's logits row reads the K8 head from host memory
(6 ms once per request instead of 2.9).

**Bit-exactness** (nano_run, full model, `--trunk8 --head8`, 400 tokens, prompts code and prose of the MTP tree work,
greedy and sampled T 1 min_p 0.005 seed 42 `--cand`): a process without the option (mtp 0, then `--mtp 1 --mtp-hot
32768`, the same tokens) against a process with `--head-screen 16384 --screen-runs 0,1,3,2` (screen off and on, without
and with drafts) and one with `--mtp 1` without hot ids (screen drafts): the same 400 ids in all 4 cases and all runs.
The test caught a real bug on the way (a list stride, wrong only for the second row of a verify pass). nano_golden
`--head-screen`: the decode graph gives the same bits as the launches one by one.

Rows that read the full head (C = 16,384; mean / largest survivors per row):

| run | rows | full head | survivors per row |
| --- | ---: | ---: | ---: |
| code, greedy | 399 | 0 | 50 / 855 |
| code, greedy, mtp 1 | 504 (252 steps) | 0 | 56 / 1,148 |
| prose, greedy | 399 | 0 | 153 / 1,845 |
| prose, greedy, mtp 1 | 542 (271 steps) | 0 | 188 / 2,993 |
| code, sampled | 399 | 0 | 991 / 19,908 |
| code, sampled, mtp 1 | 520 (260 steps) | 0 | 1,145 / 19,908 |
| prose, sampled | 399 | 0 | 3,723 / 54,524 |
| prose, sampled, mtp 1 | 580 (290 steps) | 1 step (a row of 95,426) | 4,651 / 95,426 |

(With the first version, a row cap of C and no batches, sampled prose read the full head in 21 of 399 rows and 38 of
290 verify steps.)

**Speed.** nsys, sampled prose with `--mtp 1 --mtp-hot 32768`: the head 2.87 ms (on the GPU) against 1.92 ms median,
2.10 mean with the screen (screen 1.63, rescoring 0.16 median, 0.34 mean); the round period 25.51 -> 24.56 ms median.
nano_golden `--timed 20 --trunk8 1 --head8 1` (greedy decode steps, graph), A B B A twice: medians 22.55 / 20.24 /
20.16 / 20.95 and 20.76 / 20.05 / 21.27 / 20.86 ms, minimums 21.13 / 19.95 / 19.83 / 20.83 and 20.74 / 19.64 / 19.60 /
20.75: about -1.1 ms a step (5 %). nano_run 400 tokens, sampled, `--mtp 1 --mtp-hot 32768`, tok/s A / B:
A B B A A B B A in one session, code 60.01 / 61.63 / 62.22 / 60.24 / 59.28 / 61.58 / 61.75 / 59.46 (A 59.75, B 61.80:
+3.4 %; verify median 24.50 -> 23.43 ms), prose 53.42 / 54.29 / 52.88 / 51.63 / 50.85 / 54.87 / 54.38 / 52.25 (A 52.04, B
54.11: +4.0 %; verify 25.11 -> 24.10 ms). Two earlier A B B A rounds of 4 runs (the first before the seeds fix and the
batches) ranged from -3 to +6 % (the drift between runs here is about 5 %).

**Decision.** The option pays a little and never changes a token: about 1 ms of a 20-25 ms step (+3-4 % tok/s with
MTP, 5 % on greedy steps), 0.28 GiB less GPU memory. It costs 3 ms on each prompt's logits row, 6 ms on a step with a
penalised or logprobs request (the whole K8 head from host memory), and 0.75 GiB of pinned host memory. Kept, default
off. What would make it pay more: a gather that reads whole 128-byte lines (pairs of rows share them), or a K8 product
that reads host memory at the 242 GB/s the probe measures (prod8 gets 134).

## Head rows skipped by a score bound (lever 34, 2026-12-20: dropped)

The idea (from spark.cu's greedy head): read a head row only if a cheap upper bound on its logit can still reach the
best logit (greedy) or best - 5.3 (the app's min_p 0.005 at T 1), so most of the 454 MB screen would not be read.
Checked offline before any code: the 1,802 final hidden rows of the head screen study (nano_run `--dump-h`, code and
prose, greedy and sampled, `--trunk8 --head8`), the exact logits from the K8 form of `output.weight` (head8's rounding),
and for each bound the rows it cannot rule out, counted against M, the row's exact maximum (the best case: a kernel
would only have a lower bound L <= M before reading the rows). Storage rounding of the bound data and f32 slack left
out, which only makes the numbers look better than a real kernel's. Scratch `bound.py`, `rownorm.py`.

What the numbers are up against: ||x|| median 117.7 (79.8 .. 181.3); head row norms 0.47 .. 1.70 (median 0.93); the
exact maximum logit median 23.1 (8.8 .. 36.1); max - 2nd 1.70, max - 8th 6.6, max - 64th 12.7. Cauchy-Schwarz needs
||w_v|| ||x|| < M, i.e. ||w_v|| < 0.2 at the median row, and the smallest head row has 0.47. The hidden rows are not
carried by a few dimensions either (the top 8 / 32 / 128 / 512 of 3,072 hold 21-24 / 34-36 / 47-50 / 72-74 % of
||x||^2), and W's spectrum is flat past its first directions (top 16 / 64 / 256 / 1,024 singular directions: 21.0 /
23.6 / 31.9 / 57.5 % of its energy).

| bound | data per row | data MB | greedy: rows kept, median / p90 / max | greedy: skipped | min_p 0.005: rows kept, median / p90 / max | min_p: skipped |
|---|---:|---:|---|---:|---|---:|
| Cauchy-Schwarz, one norm per row | 2 B | 1 | 262,144 / 262,144 / 262,144 | 0 % | 262,144 / 262,144 / 262,144 | 0 % |
| segment norms, 16 segments (spark.cu's) | 32 B | 8 | 262,144 (all) | 0 % | 262,144 (all) | 0 % |
| segment norms, 48 segments | 96 B | 25 | all | 0 % | all | 0 % |
| segment norms, 96 segments | 192 B | 50 | all | 0 % | all | 0 % |
| exact on the 64 / 256 / 1,024 dims of largest mean x^2, norm bound on the rest | 66 / 258 / 1,026 B | 17 / 68 / 269 | all / all / all | 0 / 0.03 / 1.1 % | all | 0 / 0 / 0.3 % |
| W's top 16 singular directions exact, residual norm x the rest of x | 34 B | 9 | 256,914 / 257,927 / 259,095 | 2.2 % | 257,808 / 258,464 / 262,144 | 1.8 % |
| the same, 256 directions | 514 B | 135 | 256,216 / 257,708 / 258,939 | 2.4 % | 257,464 / 258,312 / 260,149 | 2.0 % |
| the same, 1,024 directions (+16 residual segments: 3.7 / 2.7 %) | 2,050 B | 537 | 253,864 / 256,946 / 258,751 | 3.5 % | 256,194 / 257,955 / 259,530 | 2.6 % |
| x's top 256 principal directions (fitted on half of the rows; the other half) | 514 B | 135 | 257,064 (median) | 5.2 % | 262,144 (median) | 2.1 % |
| x's top 512 principal directions (held-out half) | 1,026 B | 269 | 249,700 (median) | 20.8 % | 257,098 (median) | 11.8 % |
| x's top 1,024 principal directions (held-out half) | 2,050 B | 537 | 161,098 (median) | 46.7 % | 244,329 (median) | 28.4 % |

(The NVFP4 screen itself, read whole, is the bound that works: with its residual norm per id it leaves 36 ids per row
at greedy and 438 at min_p, median, "Head screen" above; the question here was only whether the screen's reads can be
skipped.)

**Verdict: dropped.** No bound skips a useful share of the rows: the segment norms spark.cu uses skip none here
(the plain bound ||w_v|| ||x|| is about 0.93 x 118 = 110 at the median, against a largest logit of 23), and the only bound that skips a third to a
half of the rows (x's 1,024 principal directions) reads 537 MB of bound data, more than the 454 MB screen it would
save. Nothing was built.

## Quantizer codes written by the rows' producers (lever 29, pr-nano-l29, 2026-12-20)

On the prompt path with -Best's options (`prompt_t4x2` on the trunk4 groups gdp, dsa, dense, shared; `prompt_a8 2` on
the K8 rest), every NVFP4 block linear's input went through kern/prod's A4 quantization pass (`prod_a4_quantize`) and
latent up's through the int8 group pass (`prod8g_quantize`): a kernel that reads the bf16 rows back that the kernel
before it had just written. Per 8,192-row chunk (40 blocks: 32 GDP, 8 DSA, 4 dense, 28 MoE) there were 112 A4 passes
(GDP in 32, GDP wo 32, DSA in 8, DSA wo 8, dense w1 4, shared w1 28) and 28 int8 passes (latent up).

**The ceiling, measured first** (NIBBLER_NANO_PROF, NIBBLER_NANO_PROF_MIN=8192, nano_long `--blocks 40 --n 16400
--chunk 8192`, -Best's prompt options + moe_sparse; 8 full chunks): the A4 passes 269.4 ms and the int8 passes 10.6 ms
of 12,730 ms GPU time, 35.0 ms per chunk of 1,591 (2.2 %). Of those, the passes whose input comes from a stream read or
the latent combine (GDP in, DSA in, dense w1, shared w1: 72 of the 112 A4 passes; all 28 int8 passes) about 24 ms per
chunk (1.5 %; the 40 left, GDP wo and DSA wo, took 82.5 ms of the 8 chunks in the run below). The other 40 read the GDP
core's and the attention's outputs, whose rows' unit needs the amax over all heads of a row: not simple in those
kernels, left as they are.

**What changed** (option-free; `Forward::qfuse`, NIBBLER_NANO_QFUSE=0 at create or nano_long form bit 16 for the old
passes):

- `k::reads` / `k::write_read` (kernels.cu `rw_kernel<.., kA4>`) take an `A4To`: the first read's normalized bf16
  values go through shared memory (12 KB) into a4.cuh's `quantize_row`, the function kern/prod's pass runs, so the A4
  rows and units are the pass's bytes. Where nothing else reads the bf16 rows (GDP's xa_, the FFN's xf_), they are not
  written at all; the DSA input xa_ keeps them (the indexer reads them), and so does every pass with a probe.
- `k::moe_combine16_g32`: the combine's thread holds values 32 w + lane + 256 j, so a group of 32 is one warp's values
  of one j; it writes k8.cu's group scale (`pow2_at_least(amax / 127)`, now shared in act.cuh) and codes in group order.
- forward.cpp: `pass()` asks for the A4 rows when the read feeds an NVFP4 product of `lin()` (block mixer's input,
  FFN w1); `lin()` skips its pass when its input is the rows the producer quantized (`a4_src_` / `q8_src_`, cleared by
  every other writer of those buffers: lin()'s own passes, the activations' fused quantizers). Decode is untouched.
- Cost moved into the producers (same run pair, normalized to the GDP input product's clock): mixer write +30 ms, FFN
  write +14, latent combine +10 per 8 chunks; the `rw_kernel` form with two reads and A4 takes 64 registers (48 before)
  and 13.6 KB shared.

**Speed** (nano_long `--speed-forms`, one process, forms interleaved 7 23 23 7 x 3; form 7 = the new path, form 23 =
the same binary with lin()'s passes; -Best's prompt options + moe_sparse, 40 blocks, chunks of 8,192; tok/s):

| reads | new path (form 7) | quantization passes (form 23) | |
|---|---|---|---|
| 8,192 tokens | 5,531 5,656 5,660 5,623 5,645 5,612 (mean 5,621) | 5,446 5,531 5,509 5,513 5,549 5,391 (5,489) | +2.4 % |
| 32,768 tokens | 5,847 5,467 5,452 5,438 5,281 5,428 (5,480) | 5,861 5,606 5,112 5,302 4,932 5,047 (5,290) | +3.6 % |

The 8K run is clean (each of the 6 pairs favors the new path). The 32K run drifted down with heat (its first A B B A
group alone: -1.3 %, the other two +4.6 % and +7.3 %), so +2-3 % is the fair reading; an earlier 32K run was thrown away
(its reads ranged 3,741 to 5,533 tok/s within one process, means 4,564 new against 4,673 old). More than the 1.5 %
ceiling of the passes alone: the bf16 rows no longer written (64 reads per chunk x 50 MB) and the kernel boundaries
gone count too. Not measured on the server.

**Bits** (the same codes and scales, so the same values): nano_long with -Best's prompt options, `--n 8208`: section A
(prompt with probes) streams digest 4abe0e90702bddef from the unchanged build (l29base), the new path and the new
binary's form 23; section C (prompt without probes, the bf16 rows of xa_ / xf_ not written; new digest printed by
nano_long) 3dbe63d1289d0754 with both forms. Unchanged paths: `nano_long --n 8192 --trunk8 1` streams digest
27a0274971d0140f PASS, nano_golden `--trunk8 1 --head8 1 --mtp 1 --mtp-hot 32768` streams and logits
7f323aff548fb947, greedy tokens equal the reference's 40, PASS, with `--timed 24` digest b25dc85aa103ae58 (launches and graph); nano_engine_test `--copy 16 --mtp 1
--mtp-hot 32768 --moe-sparse 1 --prompt-moe4 1` PASS. Linux not built (Windows only for now).
