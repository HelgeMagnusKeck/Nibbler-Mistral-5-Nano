# engine - the forward pass, the decode round and the Engine (design milestones M1, M2, M3, M5, M6 and M8)

`core.h` - `engine::Core`: the model loaded and placed (src/load), slot state (GDN states, KV pages, PLE rings,
TAIL, token history, DFlash 2 ring) and the round of design A10/A11 as one CUDA graph per bucket (1, 2, 4, 8, 16, 32
rows) and form (full: head, accept, commits; full + drafter block; prompt: no head, every row kept), PDL in every
kernel (F3). Per-round values (rows, tokens, slot tables, sampling, draft-commit rows) are written by the host into a
mapped control block; the round's first kernel copies it to device memory (`copy_words`) and every kernel reads that
copy. The host resets a mapped done word, launches, spins.

- `window(WindowIn[], Mode, WindowOut[])` - up to 32 slots (`kMaxWindowSlots`; 8 in M6, 16 in M8, 32 since batch-tp) and 32 rows
  in one round, at most 16 of the slots drafted (`kDraftSlotsPerCall`). `Mode::decode`: row 0 = the last
  accepted token, rows 1.. = drafts; `accept` (kernels.cu) samples t_j per row on the device, keeps drafts while
  d_{j+1} == t_j, cuts at stop tokens or the budget, writes keep into the GDN and QSA slot tables and (M5) `ring_end`
  and the DFlash slot row. The GDN window does not write S for its own rows; the slot's next window replays the
  kept rows first (lazy commit, "Lazy GDN commit" below). hc reads use
  `hc::read_window` (one call per read, up to 32 rows), PLE `gather_rows` / `mix_rows`.
- DFlash 2 (M5, src/kern/draft): every round copies the `mixed` rows of hc's attention read at layers 20, 24, 28, 32,
  36 (`tap_rows`; f16 with the NVFP4 drafter, whose fc rounds its input to f16 anyway: same bits, half the bytes)
  and runs `draft_commit` (fc + k/v into the slot's 2,064-cell ring; cells beyond `ring_end` are gated by the
  accept). `WindowIn::draft` (decode, 1 slot) selects the graph with the drafter block: after the accept,
  `draft_round` proposes 7 drafts with their walk shares q (`WindowOut::draft`, `draft_q`) for the next round.
- `prompt(slot, tokens, progress)` (M3, design A16): the prompt in chunks of up to `prompt_chunk()` (8,192) rows, one
  graph per chunk bucket (64, 256, 1,024, 4,096, 8,192): `hc::read_chunk` (writes the mixed rows already rounded as
  bf16/f16 for the next product, f32 only for drafter taps; M8), `prod_rows` (x16), `gdn::chunk`, `qsa::prompt` +
  commit (their outputs r / u go straight to bf16 rows, `Layer::out16`: no `prod_round_rows` pass since 2026-12-08), `moe_prompt` (x16 form: no `p_round`; `moe_ps.cnt` is
  zeroed once at setup), PLE gather/prod/mix rows, taps into a 2,048-row tap ring; then
  the DFlash ring commit of the last 2,047 positions (64 calls of 32 rows in graphs of 1..64 calls). States are
  bit-identical to reading the prompt token by token (F4).
- M6, several slots (design A18, opt-in by `CoreOptions`, old calls unchanged):
  - `multi_draft`: round graphs whose drafter block serves every drafted slot. Drafted slots come first in the
    window. M8: one `draft_round` call serves all drafted slots (`kDraftSlotsPerCall` = 16). The drafter-block
    graphs come in tiers of 1, 4, 8 and 16 slots (`kDraftTier`); a tier exists up to min(`slots`, 16) and a bucket
    of R rows has the tiers below R (a tier above R could never be filled); the draft scratch is sized for the
    largest tier (47.8 / ~94 / 187.7 MB for 4 / 8 / 16). The kernels' slot tables (GDN, QSA, accept) are sized for
    min(`slots`, 32) plus the leaves (never more than the 32 rows). Without `multi_draft`, more than one drafted slot is
    an error; more than 16 drafted slots in one window always are.
  - `chunk_parts`: chunk buckets also as sub-graphs of a few layers ("parts", design A16 "Interleaving"; since
    2026-12-16 8,192-row chunks in 20 parts of 2 layers, see "Bigger chunks in thinner parts"; before: buckets up to
    `kPartChunk` 4,096 in 10 parts of 4 layers). `prompt_start(slot, tokens)` + `prompt_run(parts, &read, &finished)`
    read a prompt step by step: whole chunks (parts 0, up to `prompt_chunk` rows) or a few sub-graphs of a chunk of
    at most the part layout's rows (the size is chosen when the chunk starts), with decode rounds of other slots in
    between. `prompt_abort`,
    `prompt_slot`, `prompt_mid_chunk`. A chunk begun in parts also ends in parts. `prompt()` is the same job run to
    the end.
  - KV pages are reference counted: `slot_pages`, `retain_pages`, `release_pages`, `page_refs`, `kv_free_pages`.
    A reset releases the slot's pages; a page goes back to the pool at 0 references.
  - Snapshots (A17), with `snapshots` entries of 74.4 MiB in mapped pinned host memory:
    - each entry holds the 30 GDN states, TAIL, the PLE ring, the DFlash ring kv + tags, pos and prev1/prev2;
    - `snapshot_save(slot, entry)` takes 0.8-1.0 ms;
    - `resume(slot, entry, history, pages, adopt)` restores the slot at the snapshot's position with the given
      history and KV pages. `adopt` takes the pages over; otherwise they are shared and the partly filled last
      page is copied (copy on write).
    - KV cells stay in place and are never copied.
- `step()` = a 1-row window; `step_debug()`, `profile()` as in M1 (profile adds the taps + ring commit family).
- Tests (`CoreOptions::test_hooks`): `save_state` / `restore_state` of one slot (drafter ring included),
  `fingerprint()` (GDN, TAIL, KV, PLE ring and the DFlash ring cells below pos), `logits_hash`, `last_experts`.

`policy.h` - design A13: `RoundCost` (T(W) prior table with and without the drafter block, plus a per-form EWMA
offset learnt from measured rounds), `DraftCalibration` (survival of a DFlash draft by its q, 16 bins, greedy and
sampled apart, prior 0.10 + 0.85 q worth 3 drafts, memory 96), `best_dflash` (d maximising E(d) / T(1 + d),
E = 1 + c_1 + c_1 c_2 + ..).

`lookup.h` - prompt-lookup drafts: the longest suffix of prompt + output seen before proposes what followed it;
`WindowPolicy` gives D and its E/T value from the match-length class acceptance and `RoundCost`.

`generate.h` - `Generator`: one request on one slot: prompt through `Core::prompt` (above 32 tokens; else 32-row
windows), then rounds: E/T of the best DFlash window and of the best lookup window, the higher one is offered; the
drafter block runs every round unless lookup offers >= 7 drafts at >= 0.8 acceptance (then the next round has no
DFlash drafts). `GenConfig::dflash`, `draft` (lookup), `prompt_chunks`.

`generate.h` (M6) also splits a round for the batch: `begin` (no GPU work; the caller reads the prompt), then per
round `propose(max_rows, cost)` (draft source, the chance of each further draft, the slot's own best count), `plan`
(the slot's `WindowIn` with the drafts the batch granted) and `finish` (takes the slot's `WindowOut`). `round()` and
`start()` are these steps for one slot, unchanged in behaviour.

`generate.h` (M8): the thinking's ends (`GenConfig::think`, a `ThinkConfig` = src/server/engine_api.h ThinkControl).
The Generator writes them itself, in the same pass, as forced rows:
- Inside the thinking a round may emit at most `think_cap()` tokens: the budget's rest and the loop limit's rest
  (`loop_tokens` minus the current run). So the device's budget cut (`DecodeParams::budget`) lands on exactly the
  token that calls for the wrap-up or the close; a cut that was only this cap is not a finish. When `after` (a forced
  call's opening) is set, `</think>` is a device stop id while inside the thinking, so the round ends right there.
- Then the ids to force (`wrap`/`close`, then `after`) wait in a queue. The next round is `[anchor, forced...]`
  (up to 31, no drafts) with `WindowIn::force_keep` = all rows (`kAcceptForced`: every row committed, nothing
  emitted by the device). The round delivers the forced ids plus the last row's own choice (`WindowOut::choice`,
  sampled as any row: the draw is keyed by position), which the host checks for stop tokens. The drafter block runs
  in that round and drafts for that choice.
- If more forced ids wait (a queue longer than the window, or the batch trimmed the slot's rows), the last row's
  choice is not delivered: the next forced id takes its place as the next anchor (it is not committed yet), and the
  round's drafts are dropped. The same replacement turns an end token inside the thinking into `close`: the end token
  is the next anchor, never committed, never delivered.
- `Round::forced` flags the engine's own ids (their info entry is empty); `Proposal::forced` is the forced row count,
  which `Batch` lowers from the last slot on when all slots together want more than 32 rows (then that slot's
  drafter block is off). Forced rows count for the KV page check.
- Result: the slot holds exactly the delivered ids (positions 0 .. len - 2, the last one is the anchor), so the
  conversation cache closes the reply as usual and the next turn resumes from its end snapshot. No cancel, no
  re-read. `forward_tests think` checks it against fresh and cached reads (bit-exact tokens and state fingerprints).
  Through the server a request that reaches a budget of 300 gives the same reply as the old second pass and saves
  a dropped round and a 320-token re-read: median 220 ms per request (src/server/README.md, measured).

`cache.h` (M6, design A17) - `ConvCache`: conversations with their token ids, KV pages (held by reference) and up to
4 snapshots (the root and the newest).
- `find` returns the conversation with the longest common token-id prefix (idle or running) and the latest
  snapshot at or before min(prefix, P-1). A running conversation also limits it to its slot's position.
- `open` resumes from that snapshot. An idle conversation the prompt continues as a whole is taken over (its pages
  move to the slot); otherwise it is forked (pages shared, the partial page copied). Without a match the slot is
  reset.
- `snapshot`, `close` (the conversation becomes idle, with a snapshot at the end of the reply), `drop`.
- `make_room(pages)`: LRU eviction of idle conversations when the KV pool or the snapshot pool runs out; conversations a
  later request branched off (older versions of one that went on) go first (issue #6).
- `prepare`, `wait_copies`: the host tier (option, default off; see "Host tier"): evicted conversations go to pinned
  Windows RAM and come back by copies before a request's `find`/`open`.
- Exact by F4: a resumed slot holds the bits of a fresh read (the cache identity test).

`batch.h` (M6, design A18/D8) - `Batch`: several requests on the core's slots; one thread calls `add` and `step`.
- Requests beyond the slots wait in an unbounded queue.
- Prompt reads run one slot at a time. The prompt is matched against the cache; snapshot points are the end of
  the first turn (if >= 256 tokens in) and the last `<|im_start|>` before P-1; points closer than 16 tokens are
  skipped. Pieces up to 32 tokens go through windows, longer ones through the chunk path. The last point, when it lies
  near the end, is taken inside the chunk-path piece instead of cutting it (see "Snapshot inside the chunk").
- While other slots decode, the batch alternates one decode round with one prompt slice. A slice is one chunk
  part by default (2 layers of an 8,192-row chunk since 2026-12-16) (`prompt_slice_ms` 0, `interleave_chunk` 0, see Measured); with no decoder, whole chunks
  run.
- Every decode round puts all decoding slots into one window, drafted slots first. Each slot proposes its own
  drafts; the joint rule of A13 (add the row with the largest chance c while c * T(R) >= E * (T(R+1) - T(R)), 32
  rows in all) shares the rows out, with T from the batch's own `RoundCost` of multi-slot rounds. M8:
  `BatchConfig::slot_costs` (default on) gives that `RoundCost` the slot count of the round, so T is the measured
  table T(n, R) of rounds with n slots (policy.h) times one learnt factor.
- M8: `BatchConfig::whole_prompt_max` (default 256): a chunk-path prompt piece of at most this many tokens is read
  as one whole chunk graph even while others decode (one ~40-100 ms round instead of 10 sub-graphs between decode
  rounds). Longer pieces are still read in sub-graphs.
- KV pages are checked before every round (idle conversations make room; a full pool ends the newest request).
- `cancelled()` is polled before every step: a queued request leaves, a running one completes as cancelled, its
  conversation is kept up to its last consistent point.
- `view(slot)` gives the dashboard values.

`engine.cpp` - `fp4::Engine` (src/server/engine_api.h) on `Batch` + `ConvCache`.
- Up to 32 slots (`Settings::slots`, clamped to `kMaxWindowSlots`). The server's default is 8 (`--slots`).
- KV pool (the conversation cache): `Settings::kv_gib` (`--kv-gib`), 0 by default = auto (2026-12-10, branch
  pr-kvauto; memplan.h `kKvAuto*`, see "Memory plan"): 4 GiB plus the free GPU share above the block and a 6 GiB reserve, at most
  16 GiB. 4 GiB holds 197,376 BF16 tokens (kv8: 367,616) for all conversations together, 16 GiB 789,504. A 32 GiB
  share keeps 4 GiB; the 64 GiB share gets 16 (device block 40.7 GiB, 44.6 of 64 GB in use). When even 4 GiB does
  not fit, the pool gives way down to 1 GiB (`kKvAutoFloorGiB`), keeping 1 GiB of headroom for the driver
  (`kKvAutoHeadroomGiB`; 2026-12-11, branch pr-vision): the vision tower and its picture cache (1.6 GiB) are
  allocated before the engine, and a 32 GiB share then gets 3.75 GiB (185,088 tokens).
  Why: idle conversations stay in the pool until it is full (LRU). With 4 GiB, five conversations of 47K tokens one
  after the other pushed the first one out: its next turn read 46,827 tokens again (8,478 ms to the first token);
  with 16 GiB it resumed from the cache (54 ms). Writing speed is the same (new code C++, 3 runs each, 4 GiB
  222.6-223.3 tok/s, auto 221.6-227.2).
- Snapshot entries: auto (`CoreOptions::snapshots` -1): 32; when the KV pool is larger than 4 GiB (auto or set) 8 per
  slot, at least 64, half as many again with snap_stride, at most 128 (`kSnapAutoPerSlot`, `kSnapAutoMax`; since
  2026-12-20, before: 64 only when an auto pool grew), as far as the pinned room (the free RAM and the free shared GPU
  memory) keeps 4 GiB besides, in steps of 16 down to 32; fewer, down to 8, when even 32 do not fit ("Memory plan",
  "Many readers behind writers"). `NIBBLER_SNAPSHOTS` (0..4096) overrides this; 0 turns the cache off.
- A start that runs out of memory with auto pools (a CUDA "out of memory", the arena's placement check) is tried
  again with half the KV pool and half the snapshots, at most twice (`kMemoryRetries`); stderr says so ("engine: the
  start ran out of memory (...); starting again with a smaller conversation cache ...").
- Host tier: `Settings::host_cache_gib` (`--host-cache-gib`, start script `hostCacheGib`), 0 by default = off;
  `NIBBLER_HOST_CACHE_GIB` when the setting is not given (see "Host tier").
- `chunk_parts` and `multi_draft` are on when slots > 1.
- Any number of requests is accepted (the server's own connection limit, 128, applies); `Finish::cached_tokens` is
  filled.
- `think_control()` is true (M8): `RequestSpec::think` goes to `GenConfig::think`; the engine's own ids reach the
  Sink with `TokenInfo{}` (logprob 0, no alternatives) and count in `predicted_n`. `NIBBLER_THINK_CONTROL=0`
  (measurement only) reports false, so the server ends the thinking with its second pass as before M8.
- `NIBBLER_TRACE=<file>` (measurement, off by default): one line per launch-thread iteration (rows, tokens, and in
  us: between iterations, taking new requests, `Batch::step`, the round's graph launch and spin wait, the
  `Sink::tokens` calls, the status publish), appended whenever the batch falls idle. Measured 2026-12-08 (build
  srv, through `tests/server/stream_speed.py`): the spin wait is 99.9 % of a decode round; everything else on the
  launch thread is 10 us per round at the median with one request (Sink 1.9 us, publish 0.3 us) and 22 us with four
  (Sink 5.5 us); the lock between iterations never waits (max 7 us). The launch thread never waits for the server.
  M8: a `# request prompt P cached C read R generated G rounds N prompt_ms .. decode_ms .. finish F` line per
  finished request, in order with the rows (`tests/server/think_real.py measure` reads it).

(Before M6, `engine.cpp` ran on the Generator.) `run.cpp` - `nibbler-run.exe`: as M1 plus
`--no-draft`, `--no-dflash`, `--no-lookup`, `--no-chunks`, `--max-window W`. Since 2026-12-10 it runs the server's
precision set (kStageServe) unless NIBBLER_STAGE2 / NIBBLER_STAGE choose another (before: kStageDefault, the head
only), and `--profile` also measures the plain read rate of the weights' memory (the best 1 GiB read at 8 places)
and prints the pass's share of it.

Model files: `CoreOptions::model_dir`, `drafter_dir` and `w4_file` (the dense_w4 side file) default to this machine's
folders (src/model/paths.h `kDev*`); `Settings` (engine_api.h) carries all three from nibbler.exe into them (an empty
one keeps the default). nibbler.exe and nibbler-run.exe take `--models <root>` (`<root>\qwen4-nvfp4`,
`<root>\dflash2`, `<root>\w4\dense-nvfp4.safetensors`; default `<exe dir>\..\models` when it exists) and
`--model-dir`, `--drafter-dir`, `--w4-file` for single paths, and check that the files are there before the engine
opens (src/server/README.md "nibbler"). `NIBBLER_W4_FILE` still overrides `w4_file`. At open, after the load plan and
before the first allocation, the memory plan (below) sizes the pools and stops with a plain message when the
machine has no room.

### Memory plan (memplan.h, 2026-12-18)

`Core::Impl::configure()` decides everything before a byte is allocated and makes no CUDA call: the options, the load
plan (file headers), the block's buffers (a dry layout) and then `plan_pool()` (memplan.cpp, pure, CPU-tested by
`tests/engine/memplan_tests.cpp` on made-up machines). Its input is the machine as `gpu::system_memory()` reads it
(counters.cpp: DXGI's dedicated video memory = the share and shared system memory = the shared segment of the NVIDIA
adapter, the adapter's Dedicated / Shared Usage counters, `GlobalMemoryStatusEx`, the modules) and what the start
needs (the block without the pool, bytes per KV page, the pinned tables, buffers, host tier, bytes per snapshot).
- The KV pool as before (auto: 4 GiB plus the free share above the block and the 6 GiB reserve, at most 16, down to
  1 GiB when the share is short); a retry's cap (`CoreOptions::kv_auto_max`) lowers the most. On unified memory
  (since 2026-12-20) the most is what every slot's whole context needs plus a quarter (slots x context x bytes per
  token x 1.25, rounded up), at least 16 and at most 64 GiB (`kKvAutoMaxUnifiedGiB`), and the part above 16 GiB leaves
  10 GiB more free (`kUnifiedKeepGiB`) for the machine's other programs. A DGX Spark with ~118 GiB free: 8 x 256K
  with kv8 29 GiB (2.67M tokens, was 16 = 1.47M), the installer's 8 x 192K in BF16 40 GiB (1.97M, was 0.79M).
  Windows keeps 16.
- The pinned memory (cudaHostAlloc, mapped) has to fit twice: in the free RAM (`ullAvailPhys`: pinned pages cannot be
  paged out) and in the free part of the GPU's shared segment, as mapped memory counts as the process's Shared Usage
  (src/gpu README). The segment is a fixed fraction of Windows' RAM: 74 % on this machine (46.48 of 62.48 GiB), half
  by Windows' default. The auto snapshot pool takes 64 only with 4 GiB of that room to spare, else 32, halved down to
  8 when even 32 do not fit (`CoreOptions::snapshots_auto_max` caps it for a retry).
- Why (2026-12-18, a report from a 128 GB machine of the same class): with a 96 GiB share Windows had 30.5 GiB,
  17.5 free, and the old RAM check refused (22.9 GiB pinned). With the share lowered to 79.99 GiB (Windows 46.5
  GiB) the auto pool grew to 16 GiB, the RAM check let 64 snapshots (25.3 GiB pinned) pass, and the first kernel
  after the pinned allocations failed with "out of memory" (draft_screen_build, or relayout_experts with
  NIBBLER_DRAFT16); any set kv_gib kept 32 snapshots (22.9 GiB) and ran. A shared segment of half of Windows' RAM
  (23.25 GiB) explains both; the plan now refuses or shrinks before the start instead.
- A machine without the room gets one sentence with the numbers and what to do: "not enough GPU memory" (another
  program holds the share, or the share is small), "not enough memory that the GPU can map" (the segment) or "not
  enough free memory (RAM)", each with `share_advice_text()`: the NVIDIA app's setting (System > Advanced > GPU
  memory), the largest share that leaves Windows the RAM (what its programs hold now, at most 16 GiB of it, the
  pinned memory and 2 GiB; the segment's fraction for the pinned memory and 1 GiB), its percentage of the modules
  for a slider that shows one, and the caveat that the slider's value and the applied share can differ (Task Manager
  > Performance > GPU shows the applied one). On the report's machine: at most 80 GB (62 %).
- The CUDA graphs (2026-12-20, issue #4). `init()` builds them after the block, in the share: an instantiated graph
  takes ~2.6 KiB per node and ~0.4 MiB of its own (`NIBBLER_GRAPH_MEM=1`, src/gpu README), 0.12 GiB for the 64 GB
  start (1 slot, 8,192-row chunks, 36 graphs), 0.23 GiB for the defaults (108 graphs, 77,430 nodes), 0.38 GiB for 16
  slots with wide rounds and 16,384-row chunks in parts (155 graphs). `graph_estimate()` gives the plan an upper bound
  from the graphs the options build (0.17, 0.31 and 0.46 GiB for those three), `PoolAsk::graph_bytes`, and every plan,
  a set pool's too, keeps it and the 1 GiB headroom (`kKvAutoHeadroomGiB`) free above the block
  (`PoolPlan::device_need`); before, a set pool was tested with the block alone. `--plan` reports both
  (`need.deviceGraphs`, `need.deviceHeadroom`). Before the fix in src/kern/hc/device.cuh the graphs took 0.99 GiB: the
  hc window kernel's bulk copies (`.shared::cluster` destination) carried a branch to a driver routine
  (`__cuda_syscall_cp_async_bulk_unicast`) for a copy into another CTA's shared memory, and its stack made the driver
  grow every thread's local memory to 13,408 bytes at the first 16-row round, 870 MiB. A graph that still finds no
  memory stops the start with what failed, the share's free bytes and what to do (`graph_fail`); the message keeps
  CUDA's "out of memory", so a start with auto pools is retried smaller as before.
- The share advice keeps to the NVIDIA app's cap (2026-12-20, issue #4): it sets at most 3/4 of the installed memory,
  48 GB on a 64 GB machine (50 entered went back to 48). `max_gb` is capped there, and a `min_gb` whose 8 GB step
  passes the cap is the cap when the need and 1 GiB for the display fit it (the 64 GB user's start with pictures
  needs 45.6 GiB: 48, not 56).
- A start retry that fails with something other than out-of-memory (seen: "resource already mapped (208)" from the
  same 19 GiB `cudaHostAlloc` after the first try had failed for want of RAM) reports the first failure as the cause
  and what to do. The 208 itself is not understood: a clean out-of-memory from the driver (a 95 GiB request, lab
  hostretry, and the server with that forced on its first try) leaves no trace, and the retry then starts.
- The start's report has a line "memory plan: ..." (what was chosen and why, the machine's numbers).
- `Core::plan()` runs the same without starting (`plan_only`: no hash of the side file, no CUDA), for `nibbler.exe
  --plan` (src/server/README.md), on the machine's numbers Engine::plan gives it: with a nibbler server on the plan's
  port (`gpu::server_on_port`) those are `without_server()`'s, its memory free again, as the start that replaces it
  would find the machine (docs/memory.md "--plan while a server runs").
- Linux (2026-12-19, the port for the DGX Spark; never run on one). `gpu::system_memory()` reports one of two cases
  (src/gpu/system_memory.h) and the start report's "memory plan" line and `--plan`'s `system.unified` say which:
  - `unified` (the DGX Spark: cudaMalloc and pinned host memory come out of the RAM, free = MemAvailable): the same
    plan, but the block and the pinned memory are tested against the ONE free figure, each against what the other
    leaves. The pinned memory comes off first at its usual size (tables, buffers, host tier, the snapshot pool as set
    or 32), the block with the KV pool is planned against the rest (same reserve, floor and headroom), and 64
    snapshots need 4 GiB left after the block. A short machine loses KV pool first and is refused below block (pool
    at 1 GiB) + the graphs + the 1 GiB headroom + pinned, about 50 GiB free with the server's defaults, with one
    sentence that names both needs.
    No share advice. Counted apart, as on Windows, 45 GiB free would pass both tests and fail at the start.
  - not unified (WSL: the GPU's memory is the Windows host's, only pinned memory comes out of the VM's RAM): the
    Windows arithmetic as it is, the "share" being what CUDA reports.

## Where the engine stands (2026-12-10, master 114d7d9)

The user's speed test (LlamaServer `speed-test.ps1 -Port 8085`, seed 42, server defaults: 192K context, 8 slots,
the serving stage set with `dense_w4`, head approx 128, `prompt_k8` with `prompt_k8_min` 4,096):

| Test | C++ | C# | JS |
| --- | ---: | ---: | ---: |
| New code | 232.0 | 256.5 | 254.4 |
| Rewrite a file | 831.9 | 519.9 | 558.9 |
| Edit a file | 543.9 | 519.5 | 530.3 |
| Write tests | 236.0 | 298.5 | 310.5 |
| Think, then code | 184.8 | 184.3 | 190.7 |

- The 15 writing tests: 272.0 tok/s (all tokens over their writing time).
- Reading 4K / 32K / 128K tokens: 6,070 / 6,232 / 5,826 tok/s, with peaks of 6,071 / 6,466 / 6,476.
- 1 / 2 / 4 / 8 requests at once: 256 / 344 / 451 / 589 tok/s in total.
- New code, traced (`NIBBLER_TRACE`, 9 texts, 2026-12-10): 228.8 tok/s, 4.105 tokens per round, about 18.2 ms per
  round.

The sections below are the dated measurements of each step that led here; their numbers are those of their own
build and day.

## Draft source choice (2026-12-09, branch pr-accept)

One request: each round the Generator offers the source with the higher E / T (DFlash: at most 7 drafts in 8 rows;
lookup: up to 31 drafts in 32 rows, the drafter block skipped when lookup offers >= 7 drafts at >= 0.8). Two cold
starts kept a verbatim copy on DFlash rounds of 8 tokens, although lookup windows keep 31 drafts at once:

- `RoundCost` learns one offset per form (with / without the drafter block) from the rounds it sees, and the
  Generator's RoundCost starts fresh with every request. The prior table is an older build's (20.4 ms for one row;
  int35 runs 11.3 ms with the drafter block, 8.5 ms without), so the form without the drafter block, never run yet,
  was costed 8-12 ms too slow: T(32 rows) 41.3 ms instead of about 29. Now a form not seen yet takes the other form's
  learnt offset (policy.cpp `RoundCost::ms`, one slot only; the Batch's multi-slot scales live across requests).
- Lookup's prior acceptance for matches of 16+ tokens was 0.90. With it, E(31 drafts) is 9.7 tokens in about 29 ms,
  less than a DFlash round that keeps all 7 (8 tokens in about 18 ms); so the long window was never tried and the
  class never learnt that a copy keeps nearly every draft. The prior is now 0.95 (lookup.cpp `kPrior`): a wrong try
  costs one round, after which the class has learnt from it.

Before, the switch to lookup came by chance (a round whose DFlash q fell): copy/01 ran 38 rounds in `drafted m5` and
20 in `drafted copy`. Tokens are unchanged (A14: drafts never change the output).

Measured, A B B A (base = master 3bee798 build int35, fix = this branch; 15 s pauses; GPU 52-68 C at 2,340-2,359 MHz;
tok/s with drafting on, the two runs of each arm; `NIBBLER_STAGE2` = the full list):

| probe | base tok/round | fix tok/round | base tok/s | fix tok/s |
| --- | ---: | ---: | --- | --- |
| `drafted copy copy2`: copy/01 | 22.00 | 25.88 | 759 / 701 | 843 / 851 |
| copy/03 (Python) | 12.24 | 24.47 | 405 / 455 | 743 / 741 |
| copy/02 (German) | 22.62 | 24.13 | 708 / 755 | 822 / 809 |
| copy/04 (C++) | 8.42 | 25.25 | 325 / 352 | 772 / 772 |
| copy total | | | 483 / 512 | 793 / 791 (+59 %) |
| `drafted m5`: chat/03 (new code) | 4.57 | 4.74 | 234 / 262 | 271 / 264 |
| chat/01 (prose) | 1.82 | 1.82 | 110 / 131 | 131 / 107 (same rounds) |
| copy/01 | 11.58 | 25.88 | 580 / 589 | 987 / 973 |
| `think_probe 1 gen 768 0` (greedy think) | 2.81 | 2.81-2.82 | 185.3 / 187.5 | 186.1 / 187.8 |
| `think_probe 0 gen 768`, rs, T 1 | 2.69 | 2.69 | 169.6 / 170.8 | 170.9 / 170.7 |
| `batch_probe speed 1 tokens=384` (greedy code) | 3.15 | 3.20 / 3.25 | 203.0 / 204.2 | 188.5 / 196.8 |

New code and thinking never had a 16+ match here, so they run the same rounds (think: 273 / 285 rounds in all runs).
`batch_probe` is the one exception in the table: its fix runs had slower rounds (17.0 / 16.6 ms against 15.5 / 15.4,
the chip shared with another agent's job), and the drafts the policy picks follow the measured times; a rerun of
both builds alone gave the same 122 rounds and 3.15 tokens per round (204.8 / 205.0 tok/s), no lookup round taken.

Also re-checked here, no default changed (same session):
- `NIBBLER_TREE=2` (both leaves in every DFlash round) for greedy: more tokens per round (`batch_probe speed 1`
  3.15 -> 3.62-3.66, think 2.81 -> 3.04) but 7.4 instead of 5.0 rows and +2-4 ms per round; tok/s 190.4 / 208.2
  against 203.2 / 204.4, think 167.3 / 179.0 against 183.6 / 186.1, chat/03 241 / 250 against 263 / 263. Only 5 %
  of the greedy think rounds took a leaf. Policy 1 (leaves for sampled only) stays.
- Hot vocabulary (`draft_probe` chat/01-10 + copy/02, 128 tokens, pooled loop AL; `kern_draft_tests hot N`,
  candidates + walk, 1 slot): 96K AL 3.075, 436 us; 128K 3.151, 578-589 us; 160K 3.160, 727 us; full 3.170, about
  1,080 us. Against 128K: 96K -2.4 % AL for -0.15 ms per round (about -1.5 % tok/s), 160K +0.3 % for +0.14 ms
  (about -0.6 %), full +0.6 % for +0.5 ms (about -2.4 %). 131072 stays.

## Draft tree (M9)

A DFlash round may add up to two leaves: the drafter selector's second and third candidate for the first draft
(`WindowOut::alt`, src/kern/draft README "Alternatives"), as further rows for position p + 1 beside d1.
- Interface (all compatible, defaults keep the old behaviour): `WindowIn::leaves` (0..2 ids, decode mode, >= 2
  chain rows, no `force_keep`; distinct and != tokens[1]); `WindowOut::alt`, `alt_q`, `taken` (1 + the leaf kept, 0
  = none); `Core::leaf_capacity()` (leaves per window: min(2 x window slots, 16)); `GenConfig::tree` (-1: from
  `NIBBLER_TREE`, default 1; 0 off, 1 the policy, 2 every drafted round with both leaves, for tests);
  `Proposal::leaves`, `leaf_chance`, `leaves_always`; `plan(p, drafts, leaves = -1)`; `Round::leaves`, `taken`.
- Window layout: a slot's rows are `[anchor, d1 .. dd, leaf 0, leaf 1]`; a leaf sees only the anchor and the
  history (GDN: src/kern/gdn "Leaves"; QSA: src/kern/qsa "Leaves"; PLE: a spare ring per leaf, `opt.slots + k`,
  filled with the slot's tap rows by `leaf_ring` before layer 0 and copied back for a taken leaf after the accept;
  DFlash ring: the commit row of a row not kept gets position INT_MAX, so only kept rows are written).
- Accept (A14, kernels.cu): row 0 draws t0 as always (same Philox key). If t0 == d1 the chain goes on as before;
  else if t0 equals a leaf, that leaf's row draws t1 (key: position p + 2, as a chain row 1 would) and the round
  keeps 2 rows (`take` into the GDN and QSA slot tables); else 1 row. So the tokens are those of undrafted decoding,
  sampled or greedy; the next drafter anchor is the leaf's choice.
- Policy (policy.h `AltCalibration`, `best_tree`): P(t0 == alternative k) per share bin (16 bins, prior 0.8 x
  share), learnt from every DFlash round. Per round the best (drafts, leaves) by E / T(1 + d + l), with E = 1 +
  sum of the chain's chances + the leaves' chances. The batch's joint rule treats a leaf as one more row with its
  chance (only with >= 1 draft, within `leaf_capacity()`).
- Measured (2026-12-08, this Surface, through tools\gpu.ps1, median of 2 interleaved runs; base = the commit before,
  tree 0 / 1 = this build with `NIBBLER_TREE` 0 / 1). `think_probe <p> gen 1500` (the speed test's three think
  prompts, T 1, top-p 0.95, top-k 20, seed 42), tok/s and tokens per round:

  | stage 2 | prompt | base | tree 0 | tree 1 | tokens/round base -> tree 1 |
  | --- | --- | --- | --- | --- | --- |
  | head | 0 (C++) | 100.4 | 100.0 | 105.2 (+4.8 %) | 2.46 -> 2.66 |
  | head | 1 (C#) | 99.4 | 99.2 | 102.9 (+3.5 %) | 2.46 -> 2.61 |
  | head | 2 (JS) | 106.4 | 106.5 | 111.5 (+4.8 %) | 2.66 -> 2.87 |
  | gdn,hc,head | 0 | 114.9 | 114.6 | 117.2 (+2.0 %) | 2.25 -> 2.44 |
  | gdn,hc,head | 1 | 117.2 | 116.6 | 120.3 (+2.6 %) | 2.29 -> 2.48 |
  | gdn,hc,head | 2 | 111.2 | 111.0 | 116.2 (+4.5 %) | 2.22 -> 2.45 |

  About one leaf per round, 13-17 % of them taken. `forward_tests drafted m5` (greedy): head 213.6 -> 222.2 tok/s
  (+4 %, prose x1.31 -> x1.45); gdn,hc,head 323.2 -> 316.3 (-2 %: on new code the leaves are almost never taken). So policy 1 adds leaves only to sampled requests;
  greedy requests get leaves only with tree 2.
  The tree's fixed cost (tree 0 against base: the PLE ring kernel, QSA entries for leaves) is 0.3-0.5 %. Chains
  from the second candidate did not pay in the trace replay (`tree_sim`), so leaves have no children.

## Host tier (2026-12-17, option off by default: `NIBBLER_HOST_CACHE_GIB=N`, `CoreOptions::host_cache_gib`)

The conversation cache keeps idle conversations' KV pages in the GPU pool until the pool (or the snapshot pool) is
full, then evicts the least recently used one; its next turn reads the whole prompt again (47K tokens: 8.5 s to the
first token, against 54 ms from the cache). The host tier keeps evicted conversations in pinned Windows RAM instead
(the idea of a host archive tier is ALDRISE's, `fp4-ref\web\aldrise\notes\prefill-longctx.md` idea 5; own design and
code) and copies them back when a request matches them best.
- What a resume needs (Core::resume): the KV pages of positions below the restart point and one snapshot entry (GDN
  states, TAIL, PLE ring, DFlash ring; already in pinned host memory, 74.4 MiB each). The tier keeps a conversation's
  token ids, all its KV pages and all its snapshot entries (up to 4), so the match after a restore is the one the GPU
  pool would have given: the same restart point, the same takeover or fork, the same bits.
- Memory: `host_cache_gib` GiB of pinned mapped RAM, taken at start (the memory plan counts it with the snapshot pool),
  in blocks of one KV page (kv8 2.85 MiB = 256 tokens, BF16 5.31 MiB). 1 GiB holds 91,929 kv8 tokens or 49,345 BF16
  tokens of KV; a snapshot takes 27 kv8 blocks (15 BF16). A 47K-token kv8 conversation with 4 snapshots takes 0.87 GB,
  120K tokens 1.73 GB; a restore copies its pages and the snapshots up to the restart point (47K: 0.71-0.96 GB).
  LRU inside the tier too (a conversation evicted from the GPU pool is the newest there). The server pins ~23 GiB
  of Windows RAM already (n-gram table, embedding, snapshot pool); with a 64 GB GPU share Windows keeps ~64 GB, so
  8-16 GiB still leave it ~25-33 GB (arithmetic, not measured under load).
- Eviction (`evict_lru` with the tier on): the conversation's snapshot entries, then its pages, are queued as copies
  on a copy stream of its own (Core::host_put_*), each batch after the main stream's work so far (an event), and
  fenced; the GPU pages and entries stay aside (`drains_`) until their fence is done, so nothing reuses them while
  they are read. The synchronous callers (`make_room`, `alloc_snap`, `open`) wait for the fence they need
  (alloc_snap only for the entries' copies).
- Restore: before a request's find/open, `Batch` calls `ConvCache::prepare` (a request in that phase is `reading`
  with `preparing`): when a host conversation has a later restart point than anything in the GPU pool, fresh pages
  and entries are taken (idle conversations go to the tier to make room, asynchronously), the copies back are
  queued, and the request waits while the other slots decode; when the fence is done the conversation becomes an
  idle one in the GPU pool and the usual find/open resume it. The read's own pages are made room for the same way.
  With no other slot decoding the batch waits for the copies on the host.
- Copies: `cudaMemcpyBatchAsync`, one call per batch (0.05 ms of the host's time). One `cudaMemcpyAsync` per page
  costs ~30 us of host time each (574 MB in 3 MB pieces: 6 ms of host time; host-to-host copies block the host for
  their whole length). Measured (`engine_hostcache_tests copy`, 574 MB = a 47K-token kv8 conversation's pages):
  one plain copy 129 GB/s device to host, 133 host to device, 125 host to host (blocking); 192 pieces one by one
  94 / 97 / 82 GB/s; as one batch 58 / 62 / 62 GB/s. The batch is the slowest on the GPU but never holds the host;
  a copy kernel was not tried (it would compete with the rounds for SMs).
- Off (`host_cache_gib` 0, the default): no allocation, no stream, `prepare` is never called; the cache behaves as
  before bit for bit.

Measured 2026-12-17 (`engine_hostcache_tests`, serving set: stage 2 with kv8, R16, GDNC, K4X2, A16; build hostkv):

| conversation | cold read alone (= the re-read) | from the host tier alone | GPU pool, beside a writer | host tier, beside a writer | re-read, beside a writer |
|---|---|---|---|---|---|
| 47,070 tokens | 6,288 / 6,094 / 6,095 ms | 72 / 72 / 72 ms (restore 12.6 ms, 0.71 GB) | 88 / 89 / 82 ms | 167 / 165 / 151 ms (restore 54-64 ms, 0.88-0.96 GB) | 7,203 / 6,804 / 8,217 ms |
| 120,070 tokens | 17,753 / 19,939 ms | 89 / 95 ms (restore 27.4-27.7 ms, 1.56 GB) | 92 / 94 ms | 206 / 205 ms (restore 95-106 ms, 1.73-1.81 GB) | 18,099 / 24,062 ms |

Time to the first token of the next turn (`speed 47000` three runs, `speed 120000` two, one binary, the runs between
other agents' GPU jobs: the second 120K run was ~12 % slower on reads; "restore": from queueing the copies to seeing
them done). The writer (2 slots, added 120 tokens before the turn) in the last runs: a plain count, 419.7 / 393.4
tok/s before the turn came in. From the turn's arrival to its first token: with the host restore 206.0 / 246.1 tok/s
over 151 / 205 ms, longest gap between two of its rounds 43 / 50 ms; with the GPU pool resume 170.7 / 155.9 tok/s
over 82 / 94 ms, gap 47 / 56 ms; with the re-read 105.9 / 89.3 tok/s for 8.2 / 24.1 s, gap 92 / 110 ms. (Earlier runs
with a chat writer at 196 tok/s: 189 / 181 tok/s with the restore, 40 / 39 with the re-read.) The longest gap is the
resume's own prompt piece, there with either pool; the copies add 60-110 ms in which the writer keeps writing at
close to its speed. The re-read costs the writer 75-80 % for the whole read. Beside a writer the restore takes longer
than alone (54-64 against 13 ms at 47K): the copies share the memory with the rounds and the batch looks at them
only between rounds.
Identity (`engine_hostcache_tests identity`, 48 checks, PASS): agent/01, agent/07 and chat/03 (reply cut), turns 2
and 3 each from the host tier (every conversation evicted there first): the same tokens, the same state after the
prompt read (fingerprints of GDN, TAIL, KV, PLE ring, DFlash ring) and the same cached count as from the GPU pool; a
fork from a system prompt kept in the tier; a writer decoding while a restore runs keeps its tokens bit for bit and the
restored turn equals the GPU pool's; 16 conversations into a 1.5 GiB tier: 4 dropped (LRU), the oldest reads again
(0 cached), the newest comes back (1,467 cached). Small conversations' time to the first token from the tier is 1-5 ms
above the GPU pool's (61.8 against 56.6 ms for 0.29 GB). With the tier off `forward_tests cache` (43 checks) and
`forward_tests parallel` (22) pass as before; with `NIBBLER_HOST_CACHE_GIB=2` `forward_tests cache` gives 42 of 43:
the one failure is by design (its "evicted" conversation came back from the tier, 57 tokens cached, its tokens and
state equal to the fresh read's).
Not done: a copy kernel (could double the copy rate, would take SMs from the rounds); write-back ahead of eviction;
keeping a host copy after a restore (a turn changes the conversation anyway). The snapshot pool, not the KV pool,
usually decides eviction (64 entries, ~4 per conversation: 16 conversations, while a 16 GiB kv8 pool holds 1.47M
tokens), so with the tier on a conversation can move to RAM while the KV pool still has room.

## Wide copy rounds (2026-12-17, `NIBBLER_COPY_WIDE=64|128`, `CoreOptions::wide`; the server's default 128 since 2026-12-20, the core's off)

When the model copies prompt text, a lookup round of 32 rows keeps about 31 tokens in 35-38 ms, and long verbatim
runs are copied 31 tokens at a time. A wide copy round verifies up to 64 or 128 rows in one graph.
- When: one decoding slot, no prompt being read (the read's chunks share the wide window's scratch), a decode
  window without leaves and without `kSpecAccept` (lookup drafts never have it), `GenConfig::max_window` 32 and
  `GenConfig::wide` (default true). Only lookup drafts use the extra rows; DFlash drafts and forced rows stay within
  32. Several slots keep the 32-row window.
- Graphs (core.cpp): `g_wide[b]` / `g_wided[b]` (without / with the drafter block) for the buckets 64 and 128, up
  to `wide`. The row-parallel parts run their many-row forms, which give the window kernels' bits row by row (A1):
  `hc::read_chunk` (scratch `hc_cwork`), `prod_rows` / `prod8*_rows`, `moe_prompt` (scratch `moe_ps`, no route
  copy: the model view skips wide rounds), the head in 32-row slices of head2 (since 2026-12-17 after ONE screen
  product for all rows, `head2_screen_rows`, below), the DFlash ring commit in 32-row slices (`Control::hn`, `dcn`:
  live rows per slice). K8 products run the int8 tiles from 33 rows (`Prod8RowsLaunch{32}`; prompt chunks keep
  `k8_loop_rows`). GDN, QSA, PLE and the accept run their window forms on all
  rows, so the lazy GDN commit, the TAIL commit, the KV cells and the PLE ring keep exactly the accepted rows. The
  accept kernel's lanes take rows l, l + 32, .. (`kAcceptRows` 128; each row's draw is keyed by its own position).
  The PLE ring has `9 + wide` rows per slot (137 at 128, was 48); QSA scratch and the GDN stages hold `wide` rows.
- Exactness: the accept is A14 sample-and-match, so the tokens are those of undrafted decoding, greedy and sampled.
  `engine_wide_tests` checks it: on a core with 128-row rounds, copy/01, 02, 03, 04 greedy, at T 1 / top-p 0.95 /
  seed 42 and at T 0.7, one cut by max_tokens inside a copy, through `Generator::round` and `Batch`: tokens and the
  slot's state (GDN, TAIL, KV, PLE ring, position, ids) equal the same request with rounds of at most 32 rows (44
  checks, 3 wide rounds per request). Every test of the "Tests" list below passes with `NIBBLER_COPY_WIDE` unset
  and with 128 (window, drafted copy/copy2/chat/sampled, greedy, prompt identity short, cache identity, parallel
  identity, think batch/cache, tree_tests greedy sampled, spec_tests engine).
- Policy (first version, replaced 2026-12-17 by "Wide round policy" below): a geometric acceptance of ~0.97 never
  chooses 128 rows; long copies are not geometric (they hold for hundreds of tokens, then break at an edit). So
  `WindowPolicy` has an 8th class, "confirmed": a 16+ match right after a lookup round that kept all of its >= 15
  drafts (prior 0.99, weight 4 drafts), meant as the only class that may grow a round past 32 rows; it learns per
  request. (A bug let the plain 16+ class grow rounds too: below.) `RoundCost` prices a wide round as the 32-row round plus the
  bucket's extra (prior 23 / 43 ms for 64 / 128, with its own EWMA offset, so the narrow offsets never see a wide
  round). The best D under E/T then fills its bucket.
- Cost: device +0.59 GiB (40.30 -> 40.89 GiB at the server defaults), snapshot entries 74.4 -> 77.2 MiB (the PLE
  ring). GPU time of one greedy decode window (`engine_wide_tests profile`, server stage 2), ms:

  | rows | pass | hc | GDN | QSA | MoE | head (+accept) |
  | --- | --- | --- | --- | --- | --- | --- |
  | 32 | 30.8 | 2.9 | 4.3 | 1.4 | 17.5 | 1.5 |
  | 64 | 49.8 | 4.5 | 8.5 | 2.9 | 26.1 | 2.9 |
  | 128 | 77.1 | 7.5 | 12.8 | 4.6 | 33.8 | 7.3 |

  In the server a 32-row lookup round takes 38 ms, a 64-row one 54-62 ms, a 128-row one 72-85 ms (medians; up to
  100 ms in a warm run): more than the prompt chunk of the same rows (64 ms at 128 tokens), mainly the window GDN
  (sequential over rows), the four head slices (each reads the screen again) and moe_prompt.
- Measured (2026-12-17, the app benchmark's writing requests against `nibbler.exe` with the server defaults, T 1 /
  top-p 0.95 / seed 42, 2 reps per run; series off, 128, 64, 64, 128, off), mean tok/s and change against off:

  | case | off | 64 | 128 | tokens/round off -> 128 |
  | --- | --- | --- | --- | --- |
  | cpp rewrite | 812 | 994 (+22 %) | 1103 (+36 %) | 26.1 -> 55.4 |
  | cs rewrite | 497 | 515 (+4 %) | 506 (+2 %) | 12.1 -> 14.1 |
  | js rewrite | 551 | 549 (-0 %) | 535 (-3 %) | 15.0 -> 17.5-18.3 |
  | cpp edit | 534 | 519 (-3 %) | 497 (-7 %) | 13.1 -> 13.4 |
  | cs edit | 489 | 531 (+9 %) | 563 (+15 %) | 12.7 -> 15.3 |
  | js edit | 514 | 545 (+6 %) | 549 (+7 %) | 13.9 -> 16.4 |
  | cpp / cs new code | 206 / 234 | 206 / 240 | 205 / 230 | no wide rounds |

  An earlier off, 128 pair the same day: cpp rewrite 831 -> 1222 (+47 %), cs rewrite 513 -> 508, js rewrite 547 ->
  583 (+7 %), cpp edit 522 -> 524, cs edit 505 -> 572 (+13 %), js edit 531 -> 554 (+4 %). So: the long verbatim copy
  (cpp rewrite, one run of 829 tokens) gains 36-47 %; rewrites and edits that change something every few lines gain
  -7..+15 %, mostly within the run-to-run spread, because a 128-row round costs 2.1 x a 32-row round and there keeps
  only 50-90 tokens. Left off by default for that reason; cheaper wide rounds (one head pass over all rows, a
  chunked GDN form for the window) would move the break-even down.

### Wide round policy (2026-12-17, build wide2; the server's default since 2026-12-20)

The user saw writing get slower with `copyWide` 128. Reproduced through the server (the app's 15 writing requests,
A B B A off / 128, master 0a02a0a): rewrites and edits came out -3..+17 %, new code, tests and think-then-code lower
by 0-18 %. Two causes:
- **A bug**: `propose` offered every lookup round up to `wide - 1` drafts, not only confirmed ones. The plain 16+
  class learns an acceptance near 0.99 during a long copy, and then E/T prefers 128 rows at the first 16+ match after
  an edit, where the copy breaks at once: traced `[128 rows: 10 kept, 81 ms]`, `[64: 1 kept, 58 ms]` in cpp edit, one
  `[128: 11 kept, 90 ms]` even in new code. Now only a confirmed copy may grow past 32 rows.
- **No wide rounds at all in tests and think-then-code** (0 in every run), so wide rounds cannot slow them: their
  differences come from the machine (the 8-row round time, a speed index independent of the text, moved 18.7 -> 23.5
  ms between runs of one session) and from the text itself: the server samples with speculative sampling (rs), whose
  tokens depend on the rounds (the distribution does not), and the rounds follow the measured times, so two runs of
  the same request write other text (think: 2,632 to 5,850 tokens for one prompt, 2.7-3.3 tokens per round). Off
  against off differs as much. Narrow rounds cost the same with the option on: 8-row rounds 18.4 / 18.5 ms, 32-row
  rounds 43-45 / 42-45 ms (off / 128, same session).

The new rule (generate.cpp `propose`, lookup.h `CopyRuns`, `wide_rows`):
- The 32-row rule decides as before (DFlash or lookup, how many drafts). Only when it takes a full lookup window (>= 15
  drafts, all the match offers up to 31) right after a lookup round that kept all of its >= 15 drafts may the round
  grow, to 64 or 128 rows.
- How far: the copy's survival S(age, x) = P(run >= age + x | run >= age), where a run is the tokens copied in one
  piece (full lookup rounds since the last refused draft) and age its length so far. A prior (Pareto, (age + 16) /
  (age + x + 16), worth 2 runs) mixed with the runs this request has finished. The W-row round (W = 64, 128) costs T(W);
  the 32-row rounds that would copy the same tokens cost T(32) each, the m-th only if the copy gets there:
  sum_m T(32) S(age, 32 m). Both end at the same token, so the rest is the same; the W with the largest saving wins,
  none if nothing saves. T is `RoundCost` (the learnt 32-row time plus the bucket's extra, prior 19 / 40 ms, learnt
  per request from its first wide round). The prior is a little conservative: at age 32 it says P(31 more) 0.61, P(63 more)
  0.43; the 32 runs the 15 writing requests finish show 0.65 / 0.46 (age 128-256: 0.85 / 0.69).
- Offline (`sim.py` over the saved replies; T 37.5 / 58 / 80 ms): this rule +3..+46 % on edits and rewrites, an
  oracle that knows each run's length +9..+54 %, the first rule +1..+50 %, the first rule with the bug -1..+50 %.

Cheaper rounds (same bits, Core::profile below): the head's screen once for all rows (src/kern/head "One screen for many
rows": head family 5.79 -> 3.10-3.26 ms at 128 rows, 2.93 -> 2.48 at 64), and K8 products from 33 rows on the int8
tiles (a 64-row round read every K8 matrix twice as two 32-row slices: GDN family 8.46 -> 6.93 ms, the round 48.3 ->
46.6 ms). The GDN scan is 1.1 / 2.0 / 3.8 ms of the GDN family at 32 / 64 / 128 rows (src/kern/gdn "Wide decode
windows"): it must stay sequential for exact bits; its only exact lever (a value column split) would save ~1 ms at 128
rows and was not built. MoE (17 / 25 / 31 ms) reads the experts the rows route to: no exact saving there.

GPU time of one greedy decode window (`engine_wide_tests profile approx`, the serving stage set and the server's
approximate head; the table above was the exact head and stage 2 "head" only), ms, wide2 build:

| rows | pass | hc | GDN | QSA | MoE | head (+accept) |
| --- | --- | --- | --- | --- | --- | --- |
| 32 | 30.4 | 2.9 | 4.3 | 1.4 | 17.0 | 1.5 |
| 64 | 46.6 | 4.5 | 6.9 | 2.8 | 25.0 | 2.5 |
| 128 | 61.5 | 5.7 | 9.9 | 3.8 | 30.6 | 3.1 |

In the server (greedy, wide2, same session): 32-row rounds 36.1 ms (27.9 tokens), 128-row rounds 75.9 ms (80.3
tokens kept on average), 1.06 against 0.77 tokens per ms.

Policy A/B, one binary (the old rule behind a throwaway switch), greedy (`--temp 0`: the same text in every run, so
only the rounds differ), A B B A order off, 128, 128 old, 128 old, 128, off, tok/s:

| case | off | 128, new rule | 128, old rule |
| --- | ---: | ---: | ---: |
| cpp rewrite | 845 | 1,250 (+48 %) | 1,194 (+41 %) |
| cs rewrite | 526 | 578 (+10 %) | 535 (+2 %) |
| js rewrite | 562 | 616 (+10 %) | 588 (+5 %) |
| cpp edit | 615 | 710 (+15 %) | 672 (+9 %) |
| cs edit | 531 | 586 (+10 %) | 577 (+9 %) |
| js edit | 527 | 591 (+12 %) | 546 (+4 %) |
| cpp new code (no wide round) | 244 | 243 (-1 %) | 238 (-2 %) |
| cs tests (no wide round) | 308 | 300 (-3 %; one slow run, 290) | 303 (-1 %) |

The A/B above was the first version of the new rule (before the K8 tiles from 33 rows and the prior 19 / 40 ms).
Final build (wide2, all of the above), the server's defaults (sampled, rs), the app's 15 writing requests, one
session, order off, 64, 128, 128, 64, off, tok/s (each column the mean of its two runs):

| case | off | 64 | 128 | wide rounds at 64 / 128 (ms, tokens kept) |
| --- | ---: | ---: | ---: | --- |
| cpp rewrite | 855 / 743 | 1,025 (+28 %) | 1,285 (+61 %) | 14 (52 ms, 60) / 8 (69-70 ms, 104) |
| cs rewrite | 521 / 462 | 532 (+8 %) | 561 (+14 %) | 11 (55, 45) / 7 (72, 71) |
| js rewrite | 565 / 508 | 561 (+5 %) | 618 (+15 %) | 16 (56, 38) / 11 (73-74, 61) |
| cpp edit | 551 / 477 | 569 (+11 %) | 592 (+15 %) | 10 (57-58, 52) / 7 (74-78, 79) |
| cs edit | 527 / 496 | 550 (+7 %) | 572 (+12 %) | 12 (57-59, 53) / 8 (75-78, 79) |
| js edit | 556 / 527 | 563 (+4 %) | 622 (+15 %) | 14 (59-60, 50) / 8 (76-79, 91) |
| new code (3) | 216 / 244 / 239 | 227 / 248 / 239 | 219 / 249 / 242 | none |
| writing tests (3) | 248 / 283 / 275 | 240 / 286 / 280 | 246 / 285 / 279 | none |
| think, then code (3) | 193 / 182 / 189 | 192 / 185 / 181 | 189 / 182 / 192 | none |

- The second off run came out 6-14 % slower than the first on the copy cases with the same rounds (machine drift,
  AGENTS.md "Measured facts"; the same text and round counts in both). Against the first off run alone, 128 is still
  +51 / +8 / +9 / +8 / +9 / +12 %, 64 +20 / +2 / -1 / +2 / +4 / 0 %.
- New code, tests and think-then-code run no wide round with either setting; their spread (-4..+5 %, both signs) is
  rs text and drift, as between the two off runs. All 15 requests: 252.5 (off) / 254.5 (64) / 251.2 (128) tokens per
  second of writing time; those totals are dominated by the requests that never go wide.
- 128 beats 64 on every copy case; 64 stays a choice for less memory. Both stay off by default (the user decides).
- Tests, final build: `engine_wide_tests` (single batch; approx; w64; w64 approx) 44 / 44 checks each; with
  NIBBLER_COPY_WIDE unset and 128: forward_tests window, drafted copy2 chat sampled, greedy, prompt identity short,
  cache identity, parallel identity, think batch, think cache, tree_tests greedy sampled, spec_tests engine all PASS.

## QSA bound form 3: the chunk's group keys once in f16 (2026-12-17, src/kern/qsa README "Keys once per chunk")

`qsa::bound_form()` (default 3; `NIBBLER_BOUND_FORM=0..3` for A/B, read once) decides at layout whether the prompt
chunks get `ckg16` (`prompt: attention`, `qsa::scratch_kg16(ld_scores)` = 66 B per position of max_context: 34.6 MB at
524,288, 69 MB at 1M; separate from the shared scratch region). With it each chunk's `qsa::prompt` converts the
slot's group keys once (`kg16_kernel`) instead of every bound CTA converting them again; forms 0-2 allocate nothing
more. Exact: the same selections and outputs (`forward_tests prompt identity short long` prints the same lines with
form 1 and form 3, timings aside). Speed: the bound kernel 0.83-0.89 per tile, the QSA chunk 0.98-0.99 (tprompt),
whole reads (B A A B) 524,288 equal, 1,000,000 -3.4 % time (179.1 -> 173.0 s).

## Key16: decode selection from an f16 copy of the index keys (2026-12-17, `NIBBLER_QSA_KEY16=1`, `CoreOptions::qsa_key16`; the server's default since 2026-12-20, the core's off)

At long context the QSA indexer's selection dominates the full-attention layers of a decode round: `score` reads every
group key in f32 per 8 rows, `select` sorts every row's scores (src/kern/qsa README "Key16": at 1M and 8 rows ~8.7 ms
of the 10 layers, about 30 % of a round). With the option the pool keeps an f16 copy of the group keys plus two norms
per group, and decode windows select like the prompt tiles: f16 lower bounds (`bound16`), the sure groups, the
uncertain ones scored exactly from the f32 keys (`pick`). The 512 groups are those of score + select bit for bit, so
the tokens do not change.
- Wiring: `CoreOptions::qsa_key16` (1 on, 0 off, -1: `NIBBLER_QSA_KEY16=1` on, else off), `Settings::qsa_key16`
  (engine.cpp), server `--qsa-key16`, `tools\start-nibbler.ps1 -QsaKey16` / settings.json `"qsaKey16": true`.
- Memory: (kv_pages + 1) x 168,960 B, 660 B per token (the extra block holds the draft-tree leaves' keys), taken inside
  `kv_gib`: the pool's page cost is page + copy, so the same `kv_gib` holds 5.3 % fewer tokens with kv8 (2.9 % with
  BF16) and the device total does not grow. Off: no allocation, the pool as before.
- Where it is written: prep (window rows, and the chunk form's history rows while a prompt is read), the window
  commit (a kept leaf's group: `Commit::ikey16`), and do_resume's copy-on-write page copy copies the block with the
  page. Snapshots hold pages by reference, so they need nothing.
- Exactness: `kern_qsa_tests tdecode` (kv8 and BF16; up to 128 rows, leaves, planted keys) bit-identical selections
  and u; `prompt_long decode=512` at 128K / 512K / 1M the same token hash off and on. With the server's stage 2 set,
  `NIBBLER_QSA_KEY16` 0 and 1: `forward_tests prompt identity short` (51 checks), `prompt identity long` (6), `window`
  (17,968), `tree_tests greedy` (31), `engine_wide_tests single` (22) PASS both, their outputs equal with times
  stripped; `forward_tests drafted copy` fails the same way in both (copy/03 golden prefix 0 of 415 with this stage-2
  set; not checked on master), the same tokens, only the drafts offered differ by a few (the window policy prices
  rounds by measured time; so do tree_tests' chain rounds, 44 / 43).
- Measured (2026-12-17, `prompt_long <n> decode=512 nolookup chunk=16384 key16ab|key16ba`, serving set, DFlash only,
  greedy, ~2-3 rows per round; both forms in one process, A B B A): at 131,072 / 524,288 / 1,000,000 tokens a round
  takes 16.52 -> 15.83 / 19.13 -> 16.49 / 23.01 -> 17.55 ms (means of the pairs), 124.0 -> 129.5 / 88.7 -> 102.8 /
  65.4 -> 85.1 tok/s (+4 / +16 / +30 %), the same token hashes; reads unchanged. With prompt-lookup copy rounds (~31
  rows) at 128K: 39.16 -> 35.66 ms per round (726 -> 797 tok/s). Raw numbers: src/kern/qsa README "Key16".

## Tables in the GPU share (2026-12-19, option off by default: `NIBBLER_TABLES_GPU=1`, `CoreOptions::tables_gpu`)

- Why: the gather tables (embed_tokens 0.95 GiB, the PLE n-gram table 19.07 GiB, the drafter's codebooks 2 x 0.12 GiB)
  live in mapped pinned host memory, and pinned memory must fit Windows' shared GPU memory, a fixed part of Windows'
  RAM. On a 64 GB laptop (one user's report, server 0.4.4) that is 15.4 of 30.7 GiB: the smallest start needs 20.4 GiB
  pinned, so no share setting lets it start.
- What: `LoadOptions::tables_device` makes them device regions of their own after the others (src/load/plan.cpp; tags
  "tables: ..."), so with the option off every region, offset and allocation is as before. Only kernels read the
  tables, through `Region::ptr` / `WeightRef::ptr` (hc embed rows, ple gather, the drafter's lattice and embedding);
  no CPU code reads their rows (the PLE constants copied to the host are small device tensors either way). One copy.
- Memory plan: the tables count in `weights_device` (the block) instead of `pinned_tables`; `PoolAsk::tables_movable`
  lets a refusal for want of pinned room say when the start fits with the option, or would with another share
  (memplan.cpp, tests/engine/memplan_tests.cpp "64 GB machine"). `--plan`: `need.deviceTables`.
- Measured (2026-12-19, this laptop, 64 GiB share): `--plan` off equals master's installed 0.4.4 byte for byte in
  device and pinned; defaults on: block 54.8 GiB (auto pool 10.2 GiB instead of 16), pinned 4.8 GiB. Server A B B A
  (defaults, greedy 1,536-token coding request, 32K read): writing 227.8 / 246.1 / 238.6 / 236.4 tok/s, reading 6,407 /
  6,616 / 6,389 / 6,284 tok/s (off, on, on, off); the same tokens in all four, and in the smallest start off and on.

## N-gram table on the SSD (option off by default: `--ngram-ssd`, `CoreOptions::ngram_ssd`)

- Why: the PLE n-gram table is 19.07 GiB of the ~20.3 GiB of gather tables, and every token reads only 16 rows of it
  (128 bytes each). Pinned, it needs room the GPU can map (a 64 GB machine has too little, see "Tables in the GPU
  share"); in the share (`--tables-gpu`) it takes 19 GiB that the conversation cache could use. With the option it
  stays in the checkpoint files and the host reads the rows each window and prompt chunk needs.
- What: `LoadOptions::skip_ngram` leaves the n-gram region empty (src/load/plan.cpp: the shards are still checked, not
  placed; loader.cpp skips the empty region), so it is neither pinned nor in the block. `NgramSsd` (ngram_ssd.h) hashes
  the rows on the host (spec 06 4.1, the twin of the device hash in src/kern/ple/ple.cu), keeps a page cache of 4 KiB
  pages (`--ngram-cache-mib`, default 1024, plain host memory, clock replacement; a batch never evicts its own pages)
  and reads the misses unbuffered: on Windows a pool of 32 threads with their own `FILE_FLAG_NO_BUFFERING` handles
  (one thread issuing overlapped reads managed ~25K reads/s here, the SSD ~230-270K/s with 32 or more at once), started
  with the first batch that misses; every batch goes through them (2026-12-21: a decode round's ~130 misses took a
  median 1.7 ms this way against 2.7-3.4 ms as overlapped reads from the calling thread, which the first version used
  for small batches; 17 ms between calls, 150 calls, A B A B); on Linux `O_DIRECT` and `pread` (through the file cache
  with `POSIX_FADV_RANDOM` where the file system refuses `O_DIRECT`). `fill()` (every window) and `job_fill_chunk()`
  (every prompt chunk) stage the rows into a mapped buffer of their own (`[rows][16][128]`, 0.25 MiB for windows, 16
  MiB for 8,192-row chunks) right before the launch; `ple::Gather::staged` makes both gather kernels (one CTA per row
  and the persistent form beside layer 0) read the staged rows instead of hashing into the table. The kernels take it
  as a template argument, so without the option they are the same code as before. Same bytes, so the same bits.
- `/metrics`: `engine.ngram_ssd` with pages, hits, ssd_reads and stage_us (the time spent staging).
- Tests (tests/engine/ngram_ssd_tests.cpp): `cpu` stages 6,000 real tokens and compares every row with the bytes read
  straight from the file, cold, warm and with a 64 MiB cache that evicts all the time; `gpu --ssd 0|1` + `compare`
  read a 2,999-token prompt and take 64 greedy steps with the table pinned and on the SSD and compare the fingerprints
  of every logits row. 2026-12-20, 0.4.8 base: `cpu` 0 rows differ in all four passes; `gpu` 65 of 65 lines the same,
  also with `NIBBLER_TABLES_GPU=1`; the Linux build (GCC 13, CUDA 13.0, DGX Spark) builds everything, no warning in these files.
- Measured (2026-12-20, a Surface Laptop Ultra with 128 GB, 64 GiB share, driver 621.47, the server's defaults, base
  bfd9071, A B B A in one session; B = `--ngram-ssd`;
  prosebench, one 34,234-token read of src/engine/core.cpp, one greedy 1,536-token coding request):

  | run | Windows RAM in use | process | start | 34K read | greedy write | prose (mean of 6) |
  | --- | --- | --- | --- | --- | --- | --- |
  | A | 40.93 GB | 26.25 GB | 21.9 s | 4,080 tok/s | 217.9 tok/s | 154.6 tok/s |
  | B | 22.67 GB | 8.20 GB | 13.2 s | 2,139 tok/s | 185.3 tok/s | 123.7 tok/s |
  | B | 22.66 GB | 8.20 GB | 12.1 s | 2,624 tok/s | 189.4 tok/s | 128.4 tok/s |
  | A | 40.81 GB | 26.25 GB | 20.7 s | 3,975 tok/s | 213.4 tok/s | 153.7 tok/s |

  The greedy request gave the same text in all four runs. So: 18 GB less Windows RAM and a start 8 s shorter, for
  about 13 % slower writing, 18 % slower prose and 34-48 % slower reads. The reads wait for their pages before the
  chunk starts, and drafted rows of new text find few of their pages in the cache: what costs is the waiting, not
  the bandwidth. Left for later: read a round's pages while the GPU runs layer 0 (the gather would wait on a mapped
  flag), and the next prompt chunk's during the current one.
- Again with the server's defaults of 2026-12-20 (master with the pull request, 2026-12-21, same laptop, NVIDIA's
  checkpoint, side file v3, 524,288 context, 8 slots; two runs each in one session, one greedy coding request of 1,010
  tokens and a 96,732-token read of src/engine/core.cpp without the cache): table pinned 234.5 / 235.3 tok/s writing,
  7,527 / 7,727 tok/s reading, start 10 s; `--ngram-ssd` 219.2 / 206.6 and 6,397 / 6,541, start 8-9 s. About 9 %
  slower writing and 15 % slower reading; the same text in all four. Linux (WSL 2, GCC 14, the checkpoint on a Windows
  drive): the `cpu` test passes through `O_DIRECT`, 0 rows differ in all four passes (its timings are the WSL bridge's,
  not an SSD's).
- With every batch through the reader pool (2026-12-21, A B B A in one session, the same requests): `--ngram-ssd`
  212.6 / 204.8 tok/s writing and 6,250 / 6,173 reading, table pinned 217.0 / 231.3 and 7,025 / 7,618; about 7 %
  slower writing and 15 % slower reading, the same text in all four. The faster decode reads (above) are not clearly
  visible against the session's noise (the two pinned runs differ by 6 %).
- Checked with the other arguments: `--ngram-cache-mib` outside 64..65536 stops the server (and `--plan`) at start;
  batches are capped at 16,384 rows, the largest prompt chunk, so a large cache does not grow the per-batch reserves.
- Settings: settings.json `"ngramSsd": true` and `"ngramCacheMib"` (start-nibbler.ps1 `-NgramSsd -NgramCacheMib`, the
  Linux start-nibbler.sh, the installers' `--plan` arguments).
- Where it pays: with `--tables-gpu` the block shrinks by the 19.07 GiB. On a 64 GB machine (docs/memory.md "64 GB
  machines") the start of that section needs a 32 GB share instead of 48, or a 48 GB share holds 512K tokens of
  context. Tested with the share made to look like that machine's (`NIBBLER_DEV_SHARE_FREE_GIB=47.41` on the 128 GB laptop;
  what this cannot copy is the smaller machine's RAM): `--tables-gpu --ngram-ssd --ctx 524288 --slots 1 --kv8
  --kv-gib 6 --snapshots 32 --image-cache-mib 512` started (block 30.93 GiB of 45.81 GiB free after the vision tower,
  dedicated memory grew by the block and nothing spilled; pinned 2.48 GiB; process 4.43 GB), read a 143,079-token
  prompt at 3,388 tok/s and wrote 1,536 greedy tokens at 201.3 tok/s, prose 144.1 tok/s.

## Speculative sampling (server default for sampled requests, design A14 "rs" / spec 11 I8)

Since 2026-12-08 the server (engine.cpp) runs sampled requests with rs: about +7 % in think mode over four seeds,
+10 % at T 0.7; the price is that a seed no longer repeats the text. `NIBBLER_SPEC=match` on the server brings
back seed-exact output. Tests and probes keep `GenConfig::spec = -1` (match unless NIBBLER_SPEC says rs).

Sampled requests may accept their DFlash drafts by the speculative-sampling rule (Leviathan et al., Chen et al.)
instead of sample-and-match. `GenConfig::spec` (-1: `NIBBLER_SPEC` = `match` | `rs`, default match; 0 match; 1 rs).
Greedy requests are the same in both modes (the flags are ignored for them, `spec_tests stat`).

- **Drafts drawn from q.** With `WindowIn::spec & kSpecDraw` the drafter's walk (src/kern/draft README "Sampled
  drafts") draws each draft instead of taking the first maximum: q_e = the request's sampler (temperature, top-k,
  top-p, min-p; no penalties) on the 16 selector scores of row e given the drawn predecessor (the lattice row of
  d_{e-1}), renormalised over the candidates it keeps. It writes, per ring, a `DraftQ`: the anchor position, the
  drafts, and per row the 16 candidate ids with their exact f32 q.
- **Valid although DFlash drafts the block in parallel.** The proposal of a draft only has to be a distribution
  that is fixed before the draft is drawn and depends on nothing but the context and the drafts before it. The
  block's hidden rows depend only on the anchor and the committed context; the candidates and the lattice rows are
  functions of them; q_e is a function of them and of d_{e-1}. So q_e is a function of the accepted prefix (with the
  head-values form, `NIBBLER_SPEC_Q=head`, not even of d_{e-1}); the rule needs nothing more. A q restricted to the
  16 screened candidates is fine: it is renormalised, and the residual is taken over the full p.
- **The accept** (kernels.cu, `AcceptSlot::spec` = `kSpecRs`, set by `kSpecAccept`): row j with draft d = d_{j+1}
  computes p_j as always (penalties, temperature, top-k, top-p, min-p over the head's top-20), keeps d when
  u1 * q_j(d) < p_j(d) (probability min(1, p/q)), else draws from norm(max(0, p_j - q_j)) over p_j's kept candidates
  and the round ends there; the last row draws from p as always. Every token is then distributed exactly as an
  undrafted draw, but it is no longer the same token as the undrafted stream with the same seed.
- **Random numbers**, all Philox4x32-10 keyed by the request's seed, counter (position of the token, stream, anchor
  position, 0): stream 0 the target's own draw (counter (P, 0, 0, 0), as before), 1 the accept test, 2 the residual
  draw, 3 the drafter's draw (src/gpu/philox.cuh). Nothing is carried between rounds, a cancelled round needs no
  state. The anchor position in the counter gives every drafter block fresh draws for positions an earlier block
  also drafted.
- **Which drafts may be offered.** The rule is exact only if the decision to offer draft j does not depend on d_j
  itself (a policy that offered a draft only when it was the likely one would bias the output towards it). So in rs
  mode the walk's share output q is the row's largest share (a function of d_1..d_{j-1}, not of d_j), the number of
  drafts is a stopping rule (policy.h `stop_dflash`: draft j is offered when, with q_1..q_j known and later chances
  extrapolated, a window that includes it beats stopping before it), and the choice between DFlash and lookup drafts
  uses q_1 alone. The batch's joint rule adds a slot's rows in order of their chances, up to that count.
- **Lookup drafts** keep the match rule (they are not drawn from a q); a round uses one source per slot.
- **Tree (rs-tune):** on in rs mode, as in match mode (`GenConfig::tree`). The sampled walk writes as leaves the two
  best candidates of row 0 other than the drawn d_1 (src/kern/draft README "Sampled drafts"). The accept keeps the
  rule for the chain; when d_1 is refused, the residual draw t_0 takes a leaf whose id it is, and that leaf's row
  draws t_1 (stream 0 at position p + 2, as a chain row 1 would; only one of the two rows is ever used). This is the
  recursive rejection sampling of SpecInfer with point-mass proposals for the leaves: a leaf y offered after d_1 was
  refused is kept with probability r(y) (r = the residual), else r without y goes on; that gives the same token as one
  draw from r, so taking a leaf by matching the residual draw is that rule, and it changes no distribution. Hence the
  leaves may depend on d_1 (they are chosen after it), and their number may depend on anything but the residual draw:
  after `stop_dflash`, `best_leaves` (policy.h) adds the leaves that raise E / T. The leaf chances are learnt only
  from rounds that offered d_1 (there t_0 is a leaf only after d_1 was refused). The leaves stay out of the value that
  chooses between DFlash and lookup drafts (that choice must not depend on d_1). Measured on 3,300 recorded rows
  (`think_probe rsdump`, row 0): P(t_0 = leaf 1) 0.090 / 0.097 (T 1 / T 0.7), leaf 2 0.040 / 0.044, against 0.115 /
  0.106 and 0.061 / 0.054 for match's leaves; together with d_1: 0.80 / 0.83 per first position against match 0.76 /
  0.82. `spec_tests stat` checks the leaf rows' tokens against their p and that a leaf is taken exactly when drawn.
- **Repeatability:** the output of rs mode depends on the round boundaries, which the window rule takes from
  measured round times; two runs of one seeded request can differ (each one is a correct sample). A fixed schedule is
  repeatable (all draws are counter-based).
- Safety net: a row whose `DraftQ` does not match the window (other anchor position or draft id) falls back to the
  match rule for that row.
- **q's temperature (rs-tune):** 0.8 x the request's by default (`NIBBLER_SPEC_QT=x` overrides). Measured offline on
  recorded rows (`think_probe <p> rsdump`: every round offers all 7 drafts drawn from q and dumps per row the 16
  scores and the target's top-20; 1,755 rounds at T 1, 1,548 at T 0.7, three prompts): sum min(p, q) at row 0 is
  0.665 / 0.671 / 0.669 / 0.642 (T 1; q temperature factor 1.0 / 0.8 / 0.9 / 1.25) and 0.681 / 0.683 / 0.683 / 0.670
  (T 0.7), the expected tokens of a 7-draft round 2.54 / 2.58 / 2.56 / 2.44 and 2.82 / 2.83 / 2.83 / 2.76; 0.8 is
  best or tied in every row and at both temperatures, but the gain is about 1 %. A mix with the point mass on the
  best candidate or a q by rank only are worse. The ceiling is the drafter: p's mass on the 16 candidates is 0.92 at
  row 0 but sum min(p, q) 0.67, because q is sure of a wrong first candidate (row 0: q's largest share 0.69 on
  average, p of that candidate 0.56). For comparison, p(the greedy walk's draft) is 0.588 / 0.659.
- **The draft count (rs-tune, not changed):** a replay of the recorded rounds (`a_j = min(1, p_j(d_j) / q_j(d_j))`,
  the round time from `RoundCost::prior` minus 6 ms; tokens per ms x 1000 at T 1 / T 0.7) puts `stop_dflash` on the
  largest share at 122.0 / 136.1 (the best fixed count, 4 drafts: 116.6 / 126.7); a rule that knew sum min(p_j, q_j)
  before the draw would reach 127.3 / 144.5. No feature known before d_j closes that gap: calibration bins by depth x
  share, the previous draft's own share (allowed: offering d_j may depend on d_{j-1}), the second share, or a renewal
  threshold (offer while the marginal tokens exceed the long-run tokens per ms instead of the round's E / T) all land
  within 121.7-122.1 / 135.6-136.4; a least-squares fit of the survival on these and the entropy explains 24 % of its
  variance against 46 % for sum min(p, q).
- Knobs for measurement: `NIBBLER_SPEC_Q=head` (q from the head values of the row alone, no lattice),
  `NIBBLER_SPEC_QT=x` (q's temperature = x times the request's, default 0.8), `NIBBLER_TREE=0` (no leaves).
- Tests: `spec_tests stat|draw|engine` (tests/forward/spec_tests.cpp; stat also runs leaves, a stopping rule on
  d_{j-1}, and as a control a rule that looks at d_j, which it must catch); `forward_tests drafted sampled` prints but
  does not compare sampled output under `NIBBLER_SPEC=rs`.

Measured (2026-12-08, this Surface, through tools\gpu.ps1, NIBBLER_STAGE2=gdn,hc,head,attn_q,attn_k,attn_o,shared).
Before rs-tune (master 11296a2: q at the request's temperature, no leaves), seed 42, 3 rounds: rs against match
+12 % / +5 % / -3 % on the three think prompts, -2 % at T 0.7. rs-tune (leaves, q at 0.8 x T), interleaved base /
rs, 3 rounds, median; base = master 11296a2 (match), rs = this build with `NIBBLER_SPEC=rs`. `think_probe <p> gen
1500` (T 1, top-p 0.95, top-k 20, seed 42) and `forward_tests drafted sampled` (T 0.7, 96 tokens, chat/03 + chat/07,
total tok/s with drafting on):

| test | base tok/s | rs tok/s | rounds base / rs | tokens/round base -> rs | drafts kept base -> rs |
| --- | --- | --- | --- | --- | --- |
| prompt 0 (C++) | 128.3 | 138.3 (+8 %) | 128.3 120.7 128.5 / 138.3 146.9 115.8 | 2.50 -> 2.98 | 48.9 % -> 47.5 % |
| prompt 1 (C#) | 137.0 | 128.1 (-6 %) | 133.2 137.0 139.8 / 124.6 128.3 128.1 | 2.76 -> 2.55 | 51.3 % -> 40.9 % |
| prompt 2 (JS) | 137.9 | 137.8 (0 %) | 135.1 137.9 137.9 / 130.1 138.0 137.8 | 2.69 -> 2.72 | 50.7 % -> 46.1 % |
| drafted sampled (T 0.7) | 111.6 | 123.2 (+10 %) | 111.6 109.0 112.2 / 123.2 123.2 123.0 | 2.67 -> 3.07 | 46.7 % -> 44.6 % |

The rs text changes with the round schedule, and the speed with the text: seed 42's prompt 1 gives rs a hard text
(2.44-2.55 tokens per round in every run; before rs-tune its text there gave 145 tok/s), so one seed says
little. Seeds 1-4 (`THINK_SEED`, one run per seed, prompt and arm, interleaved; all arms this build; pooled = sum
tokens / sum ms over the 4 runs): match 127.1 / 123.2 / 128.3 tok/s on prompts 0 / 1 / 2, rs 145.4 / 130.9 / 129.7
(+14 % / +6 % / +1 %); all three prompts together 126.2 against 135.0 (+7 %), the think phase alone 122.6 against
133.1 (+9 %; 2.45 -> 2.77 tokens per round, drafts kept 46.4 % -> 43.9 %, drafts per round 3.12 -> 4.03). The
parts, same seeds: rs before rs-tune (q at T, no leaves) 128.1, q at 0.8 x T without leaves 130.9, leaves with q at
T 132.0, both 135.0. rs offers more drafts (about 2,100-2,250 against 1,850-1,950 per 1,500 tokens) and keeps a
smaller share. Default: match (rs is ahead on average and at T 0.7, but not on every text: up to -6 % on one
prompt at one seed; and it gives up repeatable seeded output).

## Stage 2 and score mode (M7, design A6 / A7)

- `CoreOptions::stage2` (-1 = from the environment) selects stage-2 groups, each on or off (`kStage*` in core.h):
  - `kStageGdn`: GDN in_proj [a; b; qkv; z] (fused) and out_proj as K8 (int8 rows + f32 row scale, src/kern/prod k8.h);
  - `kStageAttn` = `kStageAttnQ | kStageAttnK | kStageAttnV | kStageAttnO` (M9: four bits, gated one by one): QSA
    q_proj, k_proj, v_proj, o_proj as K8, each on its own (the indexer stays BF16); o_proj only in the attention
    layers 3, 7, 23, 27, 31, 35, 39 (`kAttnOLayers` in core.cpp; 11, 15, 19 stay BF16, tests/gate/README.md M9);
  - `kStageHc`: the 81 hyper-connection modules' down, up, inject as E4M3 + 2^x per 32 (src/kern/hc e4m3.cu);
  - `kStageHead`: lm_head as two int16 planes with the screened pass (src/kern/head head2.h);
  - `kStageShared` (M9): the shared expert's gate+up and down as K8 in layers 0..19 (`kSharedLayers`; src/kern/moe
    README "Shared expert as K8"); its gate vector stays BF16;
  - `kStageMoeY` (2026-12-09): the routed experts' outputs y stored as f16 between the down product and the
    combine, all 40 layers, decode and prompt alike (`MoeLayer::yfmt`; src/kern/moe README "y as f16");
  - `kStageKv8` (2026-12-09, A19 stage 2; passes the gate, tests/gate README "kv8"; not in `kStageServe`, but the server's default since 2026-12-20 through `Settings::kv8`): the KV pages of the 10 attention layers as int8 codes
    times a power-of-two scale per 64 values (src/kern/qsa README "kv8"; `Layer::kv8`, `Commit::kv8`): 11,680 instead
    of 21,760 B per token, so the same `kv_gib` holds 1.86x the tokens (the start-up line prints the format, the pages
    and the tokens). The format is fixed per start: pages, the resume copy (`page_b`), the fingerprint (codes and
    exponents) and the leaves follow it. The gate's stage-1 runs (NIBBLER_GATE_NULL / FAKEQ) drop it before the pool
    is sized. `NIBBLER_KV8_EMU=<group>` (tests/gate, BF16 pages only): prep rounds K and V to kv8's values with that
    group size (8..256); with 64 the cells hold exactly the values kv8 decodes to, so the logits equal kv8's bit for bit.
    Serving switch (2026-12-16): `NIBBLER_KV8=1` adds kv8 to the server's set (nibbler.exe, nibbler-run) for one
    start without spelling out NIBBLER_STAGE2, and `NIBBLER_KV8=0` drops it (`serve_stage2()`, core.cpp). To make it
    the core's default too, flip `kServeKv8` in core.h to true. Since 2026-12-20 (docs/LEVERS.md 40, the user's
    decision) the server adds kv8 itself (engine.cpp `core_options`: `Settings::kv8` -1 = on unless NIBBLER_KV8 is set,
    `--no-kv8` off); `kServeKv8` stays false so nibbler-run and the tests keep their stored forms.
  - `kStageMoeA8` (2026-12-09, in `kStageServe` since int28): the routed experts on the 8-bit tensor rate, all 40 layers,
    decode and prompt alike (`MoeLayer::a8 = 2`; src/kern/moe README "W4A8"). Default form H4: gate+up W4A8 (x as
    MXFP8, the NVFP4 weights transcoded to E4M3 per 32 values), h as int8 with a power of two per 32, down weights
    transcoded to int8 likewise, s8 x s8 (inside the quality budget). `NIBBLER_MOE_A8=gu`: form E2 (h f16, down on
    A16); `=full`: form E1 (h MXFP8, down W4A8; over the budget, for comparison). Speed: see the moe README.
  - `kStageDenseW4` (2026-12-09, in `kStageServe` since branch pr-w4def): the dense matrices as NVFP4 (E2M1 codes, an
    E4M3 scale per 16 values, one f32 scale per matrix; run by K3 on f16 rows, so `dense_a8` does not apply to them;
    src/kern/prod README "W4"). Values from our own GPTQ side file, `CoreOptions::w4_file`: `<models>\w4\dense-nvfp4.safetensors`
    or `--w4-file`, by default `<models>\w4-own-20261209-full\dense-nvfp4.safetensors`
    (src/model/paths.h `kDevW4File`, every dense_w4 matrix: 150, nothing by RTN), SHA-256 checked against
    `kW4Known` (0.5 s at start): this machine's file (41af76fd..., own corpus 2026-12-09), the release's file v3
    (7c48f390..., publishable text only, 2026-12-20; as fast on new code as this machine's, src/kern/prod README "W4
    side file from public text, v3") or v1 (5c2bc46f..., 2026-12-10, what releases up to 0.4.8 download). The start
    log names the one it loaded.
    Default skip list `kW4DefaultSkip` = `gdn_out,shared,attn_o@11,attn_o@15,attn_o@19` (the gate's choice, src/kern/prod
    README "W4 defaults"): NVFP4 are the GDN in_proj, attention q, k, v, the index q/k projection and o_proj of
    layers 3, 7, 23, 27, 31, 35, 39 (77 matrices, 573.5 MB per pass instead of 1,045.0 MB: K8 997.8 + BF16 47.2);
    GDN out_proj and the shared expert stay K8 (with dense_a8), o_proj 11/15/19 BF16. Forced output dNLL +0.0004
    (budget +0.005), free gate passes. Variables: `NIBBLER_W4_FILE=<path>` another side file (`=rtn`: every matrix by
    RTN at load, a test form), `NIBBLER_W4_SHA256=<hex>` its hash, `NIBBLER_W4_SKIP=<type>[@a[-b]],...` another skip
    list (`none`: nothing skipped; types gdn_in, gdn_out, attn_q, attn_k, attn_o, attn_v, attn_ik, shared).
    **No RTN fallback**: when the side file is missing, unreadable or its hash is wrong, dense_w4 is switched off at
    open (before anything is sized for it), the dense matrices stay K8 / BF16 exactly as in int29, and the start log
    says `WARNING: dense_w4 is OFF: <why>` (stderr and the startup report). A checked file that lacks a matrix (the
    HDCharles file: no index q/k, no GDN _a / _b) gives RTN for that matrix only, with a line in the report. The start
    line `dense_w4: N matrices as NVFP4 (N from the side file), X MB per pass (before Y MB: K8, BF16 Z MB); skip
    <list> (default): M matrices stay K8` is printed also without verbose.
  - **prompt_k8** (2026-12-09, branch pr-promptk8, default on with dense_w4; `CoreOptions::prompt_k8`,
    `NIBBLER_PROMPT_K8=0` off): the dense_w4 matrices that were K8 before (GDN in_proj, attention q, k and o_proj
    of the seven kAttnOLayers: 57 of the 77 by default; also gdn_out if the skip list does not keep it) keep their
    K8 form too, and **prompt chunks run K8 with dense_a8 (the int8 tensor rate), windows run NVFP4**. The BF16-origin
    ones (v, index q/k) and the shared expert stay NVFP4 everywhere. Memory: none extra - convert_stage2 (`both`)
    quantizes K8 first (into the KV pool), writes NVFP4 over the front of the BF16 bytes and copies K8 behind it (at
    the next 256 B; 9/16 + 1 of the 2 bytes per value fit in place). Score mode (A7, the gate) runs the decode form
    (NVFP4), so the gate and `gate_probe identity` measure what decoding does; `NIBBLER_SCORE_FORM=prompt` (gate
    measurements only) scores on the K8 form instead. The start report and stderr print the `prompt_k8:` line.
    **A deliberate exception to A1 (the user's decision):** with prompt_k8 a prompt chunk and a window give
    different bits for the same rows (K8 + int8 rows against NVFP4 + f16 rows). Still exact: chunks of every size
    and split among themselves, windows of every size among themselves, score mode against windows, and every
    path is deterministic (a prefix cached after a K8 read gives the same results every time). Not equal any more:
    a prompt read through chunks against the same prompt through windows, so a resumed conversation (reply decoded
    by windows) is not bit-identical to a fresh full read of it. **Rule: the form of every prompt row depends on the
    request alone** (its prompt and cached prefix), never on the cache's snapshot points, `interleave_chunk`, other
    slots or the scheduler: with prompt_k8, Batch (`start_read`, `Running::windows`) reads the whole rest of a prompt
    through windows when it is at most `window_prompt_max` (32) tokens after the cached prefix, else every piece
    through the chunk path (a piece of 32 tokens or fewer too: the 64-row bucket) - the rule of `Generator::start`.
    (pr-k8fix, 2026-12-10: before, the rule looked at each piece; with a cache the snapshot point at the last turn
    header left a few tokens for windows, so a greedy request with a cache gave other tokens than without one -
    spec_tests engine.) Without prompt_k8 the pieces decide as before (same bits either way). Tests:
    `forward_tests prompt identity` compares K8 chunk reads against 64-token K8 chunk reads and NVFP4 chunk reads
    (prompt_k8_min) bit for bit against 32-row windows when prompt_k8 is on (only windows when off); `forward_tests cache` runs with prompt_k8 off (the cache machinery, fresh = cached), `cache k8` with it on
    (two passes, each with a new cache: same tokens, states and cached counts; and every request with nothing to
    resume equals its fresh read without the cache). Speed and quality: src/kern/prod README "Prompt chunks on K8".
  - **prompt_k8_min** (2026-12-10, branch pr-k8min; `CoreOptions::prompt_k8_min`, `NIBBLER_PROMPT_K8_MIN`, default
    `kPromptK8MinDefault` = 4,096, 0 = K8 for every read): a read shorter than it (Batch: the request's uncached rest,
    decided once in `start_read` as `Running::w4`; `Core::prompt`: the call's length, or its `nv4` argument) runs NVFP4
    chunk graphs (`g_chunk4` / `g_part4`, captured for the buckets such a read can use), the windows' bits: exactly
    the result without prompt_k8. Why: K8 saves only a few ms below 4K tokens, while a short prompt read on K8 changes
    the text the model writes, and on the speed test's new-code prompts (9 texts, A B B A) the drafter kept 4.5 % fewer
    tokens per round (3.92 vs 4.10; ms per round equal), 215-217 vs 225 tok/s. With prompt_k8_min the same requests
    give 4.105 tokens per round and 228.8 tok/s, the K8-off texts. Reads of 4K tokens and more keep K8 (the reading tests
    4K/32K/128K).
- `stage2_from_env()`: `NIBBLER_STAGE2=gdn,attn,attn_q,attn_k,attn_v,attn_o,shared,moe_y,kv8,moe_a8,dense_a8,dense_w4,hc,head` -> those groups (attn =
  all four parts; `stage_name` prints the parts unless all four are on), `NIBBLER_STAGE=2` -> all available,
  `NIBBLER_STAGE=1` -> none (stage 1); nothing set -> `kStageDefault` = the head only, the one group that passed
  the gate (tests/gate/README.md). `Core::stage2()` and the report's `precision:` line say what runs.
  The server (RealEngine, engine.cpp) runs `kStageServe` (via `serve_stage2()`: NIBBLER_KV8 adds or drops kv8,
  2026-12-16) unless the variables choose: M9 gdn, hc, head, attn_q,
  attn_k, attn_o (seven layers), shared (layers 0..19), and since 2026-12-09 moe_y, each and all together
  through the gate; also since 2026-12-09 (int28) the 8-bit package dense_a8 (form D2) and moe_a8 (form H4),
  +12-14 % prompt speed at 4K-128K against int25, inside the quality budget (S + D2 + E2 + H4 together: KLD 0.0149
  (0.0125 measured against S's ids, tests/gate README), forced output dNLL -0.0011; the kernels: 0.0170, -0.0023).
  To serve without them, set NIBBLER_STAGE2 to the old list `gdn,hc,head,attn_q,attn_k,attn_o,shared,moe_y`. Since
  branch pr-w4def also dense_w4 with the calibrated side file and the default skip list (above): forced
  output dNLL +0.0004, 471.5 MB fewer bytes per pass. A NIBBLER_STAGE2 list without `dense_w4` runs as before (the
  int29 form is `gdn,hc,head,attn_q,attn_k,attn_o,shared,moe_y,dense_a8,moe_a8`); a missing or wrong side file
  gives that form too, with the warning.
- Conversion at start (`convert_stage2`, after the expert re-layout, before graph capture), each in place with the KV
  pool as staging: K8 matrices are written over the front of their BF16 bytes (1.28 GB left unused in place with
  gdn + attn, reported); hc modules by `hc::convert_e4m3`; the head by `head2_convert` after the drafter's NVFP4
  screen was built from the BF16 head; the drafter then rescores its screened ids with `head2_rescore_ids`
  (src/kern/draft, `DraftModel::head2`). All groups together: 0.05 s.
- K8 runs in every form: `prod8` in window/decode rounds, `prod8_rows` in prompt chunks (32-row slices up to
  `CoreOptions::k8_loop_rows` = 64 rows, above that the int8 tile products of src/kern/prod, which decode the codes
  in shared memory: no scratch; M9 removed the expansion to a 50 MB bf16 scratch).
- Stage-2 head in rounds: `head2` with per-row flags in the control block: `hfull` (exact lse / logprobs: score
  rows, `WindowIn::full_head` = the request wants logprobs, and every row with `CoreOptions::head_exact`, which the window
  identity tests set because they compare whole logits rows) and `hk` (greedy rows without penalties screen for their top 1, the
  others for 20). Debug rounds use `head2_full`.
  `NIBBLER_HEAD_APPROX=C` (1..480, default 128 since 2026-12-09, 0 = off; src/kern/head README "Approximate head"): the
  head screens with an NVFP4 copy of itself (286.1 MB more device memory, built at load) and takes every result from the
  exact values of the C best screened ids. Full rows (logprob requests, `head_exact`) and score mode keep the exact head
  (`Head2::exact_full`: every logit exact), so logprobs cover the whole vocabulary. Studies:
  `NIBBLER_DUMP_H=<file>` makes score mode append every chunk's f32 head input rows h to the file.
- Score mode (`CoreOptions::score`, chunk path required, 254 MB logits scratch): `Core::score(slot, tokens, gather,
  ScoreRows*)` reads the tokens in chunks; per chunk the final mixer read, then the head on every row in blocks of
  256 rows (`prod_rows` on the bf16 rows, or `head2_full` per 32 rows on the f32 rows with the stage-2 head, as
  decode: bf16 rows would be rounded twice and differ from decode) and `score_select` (score.cu: log-sum-exp, exact
  top-256 by radix select, rest mass, log p of the next token, log p of given ids + the mass outside them). The rows
  are the decode path's bits in every stage (`gate_probe identity`, tests/gate). `ScoreRows::experts` returns the
  routed experts of every row and layer; the overload with `force` replays given experts (`moe_prompt`'s
  `MoeLayer::force`, the gate's forced routing; forcing a run's own experts gives its bits again). Gate audit hooks (stage 1 only):
  `NIBBLER_GATE_NULL=n` changes one weight by one ulp (1: layer 0 in_proj_a [0][0], other n: a GDN in_proj weight
  by a hash of n); `NIBBLER_GATE_FAKEQ=gdn.ab,gdn.qkvz,gdn.out,attn.qkv,attn.o` replaces those weights by their
  int8-row values (K8's codes and scale, rounded back to bf16); M9: also `attn.q`, `attn.k`, `attn.v`, `attn.o` with
  options `.gN` (a power-of-two scale per N values of a row), `.bB` (B-bit codes), `.dK` (scale times 1 + K/1000:
  other roundings of the same precision), `@a-b` (attention layers a..b); `NIBBLER_GATE_LAYERS=a-b` converts the attn
  parts and the shared expert in model layers a..b instead of their default layers.

Measured 2026-12-08 (build from ff6ec62 + M7 files + m7b's head/hc; `forward_tests speed 5` rounds at position 490,
`nibbler-run --profile` byte model and pass, `drafted m5` tok/s drafting off / on, through tools\gpu.ps1):

| form | GB per pass | profile pass ms | round W=1 ms | W=8 ms | m5 off / on tok/s | m5 chat/03 tokens/round |
| --- | --- | --- | --- | --- | --- | --- |
| stage 1 | 5.384 | 20.65 | 20.72 | 27.45 | 47.9 / 196.8 | 4.49 |
| gdn (K8) | 4.375 | 16.81 | 16.75 | 24.31 | | |
| attn (K8) | 5.112 | 19.65 | 20.63 | 26.52 | | |
| hc (E4M3) | 5.052 | 19.38 | 19.59 | 27.01 | | |
| head (two-plane) | 4.877 | 19.73 | 20.26 | 27.61 | 52.7 / 211.1 | 4.49 |
| all four | 3.265 | 13.10 | 13.00 | 20.25 | 76.7 / 258.0 | 4.57 |

(gdn, attn, hc rows: one session; the stage 1, head and all-four rows: a second session.) Only the head is on by
default; with all four, `drafted copy` fails on copy/03 (its first token, where stage 1's own margin is 0.93 nats,
flips; the gdn and hc groups each flip it alone, attn and the null candidate do not), and `ref` exceeds the M1
bounds (logits up to 0.47, streams 3.5e-2); window, prompt identity, cache, parallel, greedy and the other drafted
tests pass.

M9 (2026-12-08, build s2 of stage2-more; `nibbler-run --profile 20` pass median of 3 interleaved rounds,
`drafted m5` 3 interleaved rounds, NIBBLER_STAGE2 sets, through tools\gpu.ps1). Bytes = the profile's byte model.

| set | GB per pass | profile pass ms (3 rounds) | m5 drafting off tok/s | chat/03 on tok/s | copy/01 on tok/s |
| --- | --- | --- | --- | --- | --- |
| gdn, hc, head (M8 kStageServe) | 3.537 | 13.86 (13.86, 13.97, 13.85) | 71.3 (71.4, 71.3, 70.5) | 212.5 | 702 |
| + attn_q, attn_k | 3.359 | 13.24 (13.40, 13.24, 13.23) | | | |
| + attn_o (7 layers) | 3.478 | 13.67 (13.68, 13.56, 13.67) | | | |
| + shared (layers 0-19) | 3.474 | 13.74 (13.74, 14.25, 13.74) | | | |
| + all four (M9 kStageServe) | 3.238 | 12.81 (13.00, 12.81, 12.81) | 77.2 (76.6, 77.2, 77.2) | 222.9 | 670 |

The M9 set reads 0.299 GB less per pass and the pass is 1.05 ms (7.6 %) shorter; m5 drafting off +8 %, chat/03 with
drafts +5 %. chat/01 and copy/01 write other text under the M9 set (chat/01 256 tokens instead of 44, copy/01 19.1
tokens per round instead of 22.0 with the same 439/439 golden prefix), so their tok/s are not comparable.

## Tool calls with thinking off (lever 46, 2026-12-20, pr-toolgate)

Why: issue #14 (an RTX 5090 port, our kernels unchanged) saw, on one prompt with tools and thinking off ("Read the
file ... and tell me what it does"), P(reply starts with `<tool_call>`) fall from 25-26 % with the shortcuts off
(`NIBBLER_STAGE2=kv8`; numpy reference on NVIDIA's weights 22 %) to 2-3 % with the defaults, and 4/10 real calls
against llama.cpp's 10/10. Measured here on the N1X with `tools/toolgate.py`.

**The shortcuts and their switches** (each off on its own: `NIBBLER_STAGE2` = the serving list without it):

| Shortcut | What it changes | Off |
|---|---|---|
| gdn, attn_q, attn_k, attn_o, shared | those matrices as K8 (int8 rows) | drop it from `NIBBLER_STAGE2` |
| dense_w4 | GDN in_proj, attention q/k/v, index q/k, o_proj (7 layers) as our calibrated NVFP4 (side file); overrides K8 in decode windows and short reads, so attn_o changes nothing while it is on | drop `dense_w4` (also turns prompt_k8 off) |
| dense_a8 | int8 activations into the K8 products | drop `dense_a8` |
| moe_a8 | routed experts on the 8-bit rate (H4) | drop `moe_a8` |
| moe_y | expert outputs stored as f16 | drop `moe_y` |
| hc | hyper-connection modules as E4M3 | drop `hc` |
| head | lm_head as two int16 planes; plus `NIBBLER_HEAD_APPROX` (NVFP4 screen, exact top 128) for sampled rows | drop `head` / `NIBBLER_HEAD_APPROX=0`. Requests with logprobs always run the exact head, so the P below never sees the screen |
| prompt_k8 (reads of 4,096+ tokens), prompt_k8_min | prompt chunks on K8 instead of NVFP4 | `NIBBLER_PROMPT_K8=0`; `NIBBLER_PROMPT_K8_MIN=0` = K8 for every read |
| kv8, prompt_r16 / hc2 / gdnc / a16 / k4x2 | the server's defaults since 2026-12-20 (k4x2 since 0.4.2); the core's own stay off | `--no-...` flags |
| drafts | speculative sampling keeps the distribution; the first token comes from the first decode window | `NIBBLER_SPEC=match` (seed-repeatable) |

All off = stage 1 (`NIBBLER_STAGE=1`); issue #14's "off" is stage 1 + kv8. The first generated token is always the
decode form: the prompt's last token is read by the first decode window (batch.cpp), so dense_w4 / moe_a8 decide it
even after a K8 prompt read.

**Method.** 30 named prompts (OpenAI tools for files, shell, web; agent-style tools in the Anthropic shape; two of
~6K tokens with a file in the history; the #14 shape) and a grid of 96 (4 system prompts x 2 tool lists x 12
tasks), all thinking off, a tool call the right answer. Per prompt P(call) = P(first id = `<tool_call>`) from the
chat logprobs, and P(\n | call) = the probability that the call goes on in its format, read through /v1/completions
with the rendered prompt plus `<tool_call>` (logprobs on that route are new, src/server README). Sampled: 10 or 20
replies at the server's default sampling (T 1, top-p 0.95, top-k 20), counting parsed calls and calls the parser
could not read. NVIDIA's checkpoint, the release W4 side file, `--ctx 32768 --slots 8 --no-vision`. The completions
prompt is the rendered text tokenized whole: as many ids as the chat route's on every prompt without a tool result in
its history; on those with one, 1 fewer (p11) and 17-18 fewer (the three ~6K prompts): a tool result splits
differently there. A first token of white space never came (< 0.01 %).

**P(call): no drop with the defaults.** Means over the prompts (min / max):

| Configuration | 30 named: P(call) mean / min / max | grid 96: mean / min | sampled: calls of 80 (8 prompts x 10) |
|---|---|---|---|
| defaults | 83.5 / 17.1 / 100.0 | 72.9 / 0.8 | 73 (7 unreadable, all on p02) |
| stage 1 | 77.4 / 8.3 / 100.0 | 76.7 / 2.1 | 80 |
| stage 1 + kv8 (#14's off) | 74.7 / 3.4 / 99.9 | 73.2 / 1.3 | 78 |
| installed settings (kv8, K8 for every read, r16, hc2, gdnc, a16, key16, wide 128) | 76.2 / 1.4 / 100.0 | 74.6 / 0.4 | 79 |
| without dense_w4 / moe_a8 / dense_a8 | 76.3 / 78.4 / 79.7 (means) | 74.8 / 73.4 / 74.6 | - |
| without gdn / hc / attn_q / attn_k / shared / moe_y | 78.1 / 78.0 / 79.9 / 83.4 / 81.6 / 84.3 | 71.8 / 80.9 / 77.0 / 76.3 / 76.8 / 78.5 | - |

Per prompt the hesitant ones move by tens of points between any two configurations, in both directions, with no
group to blame: "explain the project" 17 % (defaults) / 77 % (stage 1) / 33 % (kv8); "what does this repo do" 48 /
8 / 3 %; "list the project root" 91 / 32 / 5 %. A single prompt like #14's is such a draw, so its 25 -> 3 % does not
show a bias. Numpy reference (tools/ref/forward_ref.py, RadixArk's weights, ~4 min per prompt): the #14 shape (p01)
99.8 % (the engine on NVIDIA's weights: 99.6 % defaults, 99.9 % stage 1), p02 90.5 % (97.6 / 55.4). In practice the model calls anyway: where
it does not start with `<tool_call>` it writes "I'll check ..." and then calls; the sampled counts stay at 9-10 of 10
on every hesitant prompt and configuration (the #14 answer "I cannot access the file" never came).

**What does break: the call's second token.** On some prompts the model writes `<tool_call>read_file>` (or
`<tool_call>=read_file>`, `<tool_call>function=...`) instead of `<tool_call>\n<function=read_file>`, and the parser
cannot read the call: it reaches the client as text. Prompts with P(\n | call) below 90 % (of 117 different ones;
the grid repeats 9 of the named prompts):

| Configuration | P(\n after call) mean | prompts below 90 % |
|---|---|---|
| defaults | 97.6 % | 4: p02 35 %, g1001 5 %, g3002 67 %, p06 81 % |
| stage 1 | 98.8 % | 2: g1001 6 %, g3002 41 % |
| stage 1 + kv8 | 99.3 % | 2: g1001 89 %, g3002 23 % |
| installed settings | 98.7 % | 2: p02 46 % read cold (97.5 % when its prefix came from the cache: with K8 reads a resumed prompt is not bit-identical, "prompt_k8" above), g3002 3 % |
| without dense_w4 | 99.6 % | 1: g1001 55 % |
| without moe_a8 / dense_a8 / gdn | 99.1 / 99.8 / 99.4 % | 1 each |
| without hc / attn_q / attn_k / shared / moe_y | 99.5 / 99.5 / 98.3 / 97.8 / 99.0 % | 2 / 2 / 2 / 3 / 2 |
| K8 for every read (`NIBBLER_PROMPT_K8_MIN=0`), grid only | 100.0 % | 0 of 96 |

So the model does it on its own (stage 1 fails g1001 and g3002; the reference gives p02 100 %), and the shortcuts
roughly double the prompts where it happens; turning one group off moves the knife edge rather than removing it
(p02: 35 % defaults, 99.7 % without dense_w4, 5 % without attn_k, 8 % without shared). Sampled at the defaults: p02
6/20 readable calls, g1001 2/20, g3002 13/20, g2000 10/20; stage 1: 19, 2, 7, 20 of 20.

**Fix: the call guard** (src/server README "Call guard"; `NIBBLER_CALL_GUARD=0` off): when the model's id after its
`<tool_call>` is not "\n", the server writes "\n<function" itself in a second pass (as for a forced call) and the
model goes on with "=name>". Not "\n<function=": the model writes the "=" fused with the name ("=read" is one token),
and a lone "=" pushed it to other tools (p02: 13 of 20 calls went to `run_command` with shell commands instead of
`read_file`). Sampled with the guard, defaults: p02, g1001, g3002, g2000 20/20 readable calls each, every one the
right tool with the right argument (read_file src/parser.py, read_file config/settings.yaml, list_directory);
stage 1 with the guard 77/80 (3 replies without a call). Cost (greedy, one request at a time, A B B A in one session,
median of 10): a guarded call 247 / 236 ms against 167 / 167 ms for the unreadable text without the guard (+70-80
ms: the second pass); requests where it does not fire unchanged (p01 172 / 166 against 164 / 180 ms, g2004 169 / 166
against 165 / 178 ms). The engine's numbers are untouched (no KLD or identity change).

## Measured (2026-12-08, this Surface, forward_tests speed / drafted m5 / prompt speed, through tools\gpu.ps1)

Round at position 490 of copy/01, GPU+host, median of 9 (ms; keep W and keep 1 equal within 0.3 ms):

| W | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 12 | 16 | 24 | 32 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ms | 20.4 | 22.3 | 23.4 | 24.0 | 24.6 | 25.9 | 26.8 | 27.9 | 30.5 | 32.4 | 40.9 | 41.3 |
| + drafter | 26.1 | 28.8 | 29.6 | 29.7 | 31.2 | 31.3 | 32.8 | 33.7 | 36.3 | 39.0 | 46.2 | 47.6 |

Greedy, drafting off vs on (DFlash 2 + lookup), output equal token for token:

| case | off | on | tokens / round |
| --- | --- | --- | --- |
| chat/03 new code, 256 tokens | 49.4 tok/s | 140 tok/s | 4.6 |
| chat/01 prose (ends at 108 tokens) | 49 | 60 | 1.8 |
| copy/01 rewrite, 440 tokens | 49 | 588 | 22.0 |

DFlash only: chat/03 (96 tokens) 180 tok/s, 6.0 tokens/round (DFlash rounds 6.3); copy/01 227 tok/s, 7.6.

Prompt through the chunk path (incl. ring commit, median of 3): 64 tokens 1,100 tok/s, 256 2,800, 1,024 4,000,
4,096 4,280, 8,192 3,950, 11,738 (raw/14) 3,890 tok/s; 32-row windows: 695-789 tok/s; M1 60 tok/s. Per 4,096-row
chunk (nsys): hc chunk kernels ~32 %, tile products ~37 %, prod_round_rows 7 %, qsa prompt_sel 6 %, gdn scan 5 %.
M8 (read_chunk writes the 16-bit rows, moe_prompt x16 form): per 4,096-row chunk the rounding passes fall from
36 ms (prod_round_rows 25 + p_round 11) to 17 ms (prod_round_rows of the gdn/qsa outputs, 40 per chunk, left);
nsys 3 chunks 2,807 -> 2,648 ms in one session; prompt 4K 4,667 -> 4,725 tok/s (fast state, 3 + 2 runs).

M6 (2026-12-08, build m6 from a frozen copy of the tree, see Limits; `forward_tests parallel speed`, `cache speed`,
`parallel rounds`, `prompt small`, `parallel interleave`).

Several requests at once: each request gets its own coding task (`code`: C#, C++, JS, Python, Rust, Go, Java, TS,
thinking off), greedy, exactly 512 output tokens per request. The numbers are total tok/s over the decoding time;
wall time including the prompts is within 1 %:

| at once | 1 | 2 | 4 | 8 |
| --- | --- | --- | --- | --- |
| drafts on | 101 | 153 | 238 | 313 |
| drafts off | 38.8 | 79.3 | 139 | 207 |
| tokens per request-round (on) | 3.41 | 3.16 | 3.45 | 3.13 |
| Basalt 0.7.1 (1,536 tokens, sampled, same prompt) | 150 | 231 | 303 | 432 |

With 8 at once, 8 x 4 rows fill the 32-row window, so drafts are capped at 3 per slot. Capping a slot at 3 or 5
rows gave 243 / 296 tok/s at 8 at once (384 tokens), and 4 at once gave 179 / 222 / 211 tok/s with 3 / 5 / 8 rows.
The joint planner's choice is at least as good as these fixed caps.

Chat goldens (natural ends, 66..256 tokens) give 139 / 223 / 205 / 221 tok/s on and 46 / 81 / 133 / 169 off. In
that set the short requests leave the window part-empty.

Round time by slots x rows per slot (`parallel rounds 3`, ms, median; without / with the drafter block for every
slot):

| slots | 1 row | 2 | 4 | 8 |
| --- | --- | --- | --- | --- |
| 1 | 22.6 / 27.7 | 22.7 / 34.4 | 29.0 / 36.0 | 34.4 / 40.8 |
| 2 | 28.5 / 34.8 | 30.6 / 37.2 | 33.6 / 40.1 | 39.0 / 45.1 |
| 4 | 34.1 / 39.2 | 37.2 / 46.1 | 47.5 / 52.2 | 61.6 / 71.1 |
| 8 | 39.2 / 56.7 | 52.7 / 67.7 | 69.4 / 83.8 | - |

Conversation cache, time to first token:

| case | fresh | cached |
| --- | --- | --- |
| chat/14 turn 2 (11,799 tokens) | 3,088 ms | 92.5 ms (11,776 tokens cached) |
| the same turn 2 sent again | 3,132 ms | 54.5 ms (11,796 cached) |
| agent/01 turn 2 (396 tokens) | 174 ms | 90 ms |
| agent/01 turn 3 (460 tokens) | 184 ms | 92 ms |
| fork from one system prompt | 144 ms | 85 ms |

The first turn of a conversation with a new system prompt pays for its snapshot points: agent/01 turn 1 takes
229 ms instead of 152, because the read runs in three pieces. A snapshot save takes 0.8-1.0 ms.

Prompt-size threshold (`prompt small`, best of 5, ms):

| tokens | 16 | 32 | 33 | 48 | 63 | 64 | 96 | 256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 64-row chunk | 38.9 | 50.0 | 51.6 | 57.7 | 62.0 | 62.3 | 70.5 | 104 |
| 32-row windows | 29.3 | 43.0 | 59.9 | 74.3 | 83.9 | 84.4 | 128 | 342 |

For 33-63 tokens the chunk path wins; the threshold of 32 stays.

Interleaving: an 8,192-token read while one writer decodes (no drafts).

| setting | read time | writer rounds during the read | writer gap, longest / mean |
| --- | --- | --- | --- |
| one sub-graph per slice (default) | 2.37 s | 21 | 131 / 109 ms |
| `prompt_slice_ms` 60 | 2.37 s | 21 | 131 / 109 ms |
| `interleave_chunk` 1,024 | 3.95 s | 81 | 59 / 49 ms |

All three rows are from one session; an earlier session measured 2.8-4.7 s for the same reads.

One sub-graph of a 4,096-row chunk takes about 90-110 ms, against the design's estimate of 60 ms.

That measurement is one read beside one writer: there `prompt_slice_ms` changes nothing. It does change the case of
many long reads queued behind several writers (next section).

### Many readers behind writers (2026-12-20, `--prompt-slice-ms N`, `NIBBLER_PROMPT_SLICE_MS`; default 0)

A DGX Spark owner ran 8 coding agents whose conversations grow to ~240K tokens (GitHub issue 6): an agent's ~30K-token
turn waited a long time behind the 7 writers. Reads run one at a time (`read_order_`), and while anyone writes, the
reading slot gets one chunk part per decode round: an 8,192-row chunk is cut into 20 parts of 2 layers (the start
line "chunk parts"), so the read gets ~55-60 % of the GPU and every queued read waits for all reads before it.
`BatchConfig::prompt_slice_ms` (Settings::prompt_slice_ms, `--prompt-slice-ms`, -1: `NIBBLER_PROMPT_SLICE_MS`, else 0)
lets the reading slot go on with further parts until that many ms have passed before the next decode round. The same
tokens either way (the parts and their order do not change, only when the decode rounds come between them).

Measured on the laptop (2026-12-20, branch pr-slice, `tools/agentsbench.py --agents 8 --target-tokens 98304
--turn-tokens 12000`: 8 conversations of real source text, ~12K tokens appended per turn, answers up to 200 tokens,
66 turns, 778K tokens read and 4.08M prompt tokens in all; server `--ctx 262144 --slots 8 --kv8`, the 64 GiB share:
16 GiB auto KV pool = 1.47M tokens, so no conversation was evicted in any run; A B C150 C600 C150 B A in one session
(C600's second run failed to start twice: WSL held 22 GiB of Windows' RAM, the plan refused 96 snapshots; it ran
at the end of the session with `--snapshots 64`, after the 12-agent runs below), the mean of the runs, first token
per turn):

| setting | whole run | first token mean / p50 / p90 | a turn, mean | written tok/s | 8 / 4 at once (short prompts) |
| --- | --- | --- | --- | --- | --- |
| A: the defaults (64 snapshots) | 207 / 216 s | 18.5 / 20.6 / 23.8 s | 25.2 s | 54 | 556 / 452 |
| B: `--snap-stride 32768 --snapshots 96` | 224 / 195 s | 18.3 / 20.2 / 22.7 s | 24.9 s | 55 | 552 / 460 |
| B + `--prompt-slice-ms 150` | 212 / 200 s | 9.2 / 9.8 / 13.6 s | 24.4 s | 56 | 544 / 452 |
| B + `--prompt-slice-ms 600` | 189 / 171 s | 4.0 / 2.9 / 6.7 s | 21.0 s | 64 | 558 / 473 |
| A with `--kv-gib 16 --snapshots 32` (the old rule for a set pool; after the series) | 208 / 238 s | 19.6 / 21.6 / 25.5 s | 26.7 s | 51 | - |

- The first token comes 4x sooner with 600 ms (2x with 150); the turn (first token plus 200 tokens written) and the
  whole run gain less, ~10 % at 600: the GPU does the same work, the writers' answers now wait instead of the reads.
- B is A here: every turn resumed from the snapshot at its last turn header (81 % of the prompt tokens cached in every
  run, no turn read its earlier prompt again), and 8 conversations kept 32-35 snapshots. 32 sufficed for 8 agents on 8
  slots (X runs: 32 of 32 used, no eviction); more conversations than slots: below.
- Short prompts (appbench "at once", 1,536 tokens each) read whole (`whole_prompt_max`), so the slice should not touch
  them: 8 at once 535-580 tok/s with a slice against 550-559 without, within the runs' spread (2 at once 329-438 in
  every setting). The reporter saw 503 -> 483 (-4 %).
- One writer beside one 64K-token read (scratch script, 3 reads per server, 0 / 600 / 600 / 0): the read's first
  token 12.1-16.5 s at 0 against 9.4-12.7 s at 600, but the writer's stream fell from 28-51 to 3.6-7.2 content
  chunks a second during the read, with 0.68-0.72 s stalls instead of 0.10-0.16 s. That is why the default stays 0: an interactive writer
  beside a long read (a chat while an agent reads a file) would stutter; agents that only need whole answers gain.

More conversations than slots (same session, `--agents 12 --target-tokens 65536 --turn-tokens 12000`, 8 slots,
`--kv-gib 16`, no slice; 32 / 64 / 32 / 64 snapshots; ~63 turns, 2.6M prompt tokens):

| snapshots | whole run | first token mean / p50 / p90 | a turn, mean | written tok/s | cached | evictions, turns read again |
| --- | --- | --- | --- | --- | --- | --- |
| 32 (the old rule for a set pool, and auto with < 4 GiB pinned room to spare) | 407 / 386 s | 64.1 / 68.9 / 104 s, 61.0 / 61.3 / 104 s | 70.8 / 67.3 s | 25 / 27 | 32.8 % | 29, 27 |
| 64 (the new rule: 8 per slot) | 194 / 194 s | 28.8 / 33.0 / 35.4 s, 28.7 / 33.1 / 35.5 s | 34.8 s | 54 | 70.6 % | 0, 0 |

- 12 conversations need 48 snapshots (4 each); with 32 the pool evicted a whole idle conversation 29 times and 27
  turns read their prompt again from the start: twice the time. A third 32-snapshot run (auto, which fell to 32
  because WSL held 22 GiB of Windows' RAM: "48 would leave less than 4 GiB of the pinned room") took 361 s with the
  same 29 evictions. Hence the auto pool's 8 per slot (at least 64, at most 128, half again with snap_stride), and a
  set kv_gib above 4 grows it like an auto one.
- Since lever 35 (below) a full pool gives up single entries before whole conversations: the same 12 agents on 32
  entries now take 201-205 s with no eviction and no turn read again.

### Snapshot entries before conversations (2026-12-20, lever 35, branch pr-evict)

Before, a full snapshot pool evicted the least recently used idle conversation, with its KV pages and all its entries,
for every entry it needed (`ConvCache::alloc_snap`). An agent's conversation keeps 3-4 entries (its first turn's end
when that is 256 tokens or more in, earlier turns' ends, stride points, the last turn header, the reply end), but its
next turn resumes from one of them. Now `alloc_snap` frees an entry in this order:
1. idle conversations a later request branched off at their resume point or later (`Conv::superseded`: older versions
   of conversations that went on, as with clients that render the last reply anew, issue 6; what they hold alone is
   the old reply end). A fork at a shared system prompt does not count: that source's own next turn still needs it.
2. older entries of idle conversations (`src/engine/snap_victim.h`): first the middle ones (neither the first nor the
   newest two), then the first; the least recently used conversation first inside each rank.
3. the asking conversation's middle entries (it keeps its first and newest; the new entry lies past them all).
4. of each idle conversation's newest two the one its next turn is less likely to resume from: the reply end is kept
   only for a conversation whose last turn was a takeover (its client sends replies back as written); otherwise the
   turn header stays, which serves both kinds of client (a verbatim one then reads its last reply again).
5. whole idle conversations (LRU, branched first, as before), and last the asking conversation's newest but one.

An entry is only taken from a conversation that holds it alone (a fork's inherited entries are shared with their
source, and dropping a shared reference frees nothing); running conversations other than the asking one keep theirs,
and no idle conversation loses its last entry. `make_room` (KV pages) is unchanged: dropping entries frees no pages.
`/metrics` `engine.cache.snapshots_dropped` counts step 2 and 4.

Measured (2026-12-20, `tools/agentsbench.py --agents 12 --target-tokens 65536 --turn-tokens 12000`, server `--ctx
262144 --slots 8 --kv8 --kv-gib 16 --snapshots 32`, the server's defaults otherwise; master 7ba1965 (A) against this
change (B), A B B A in one session; the same 64 turns, 2.72M prompt tokens; the agents' turns here are all takeovers):

| run | whole run | first token mean / p50 / p90 | a turn, mean | written tok/s | cached | evictions, turns read again | entries dropped / thinned |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 401.7 s | 62.8 / 65.1 / 102.4 s | 69.4 s | 27.9 | 35.8 % | 29, 27 | - / 30 |
| B | 201.2 s | 29.2 / 32.5 / 36.4 s | 35.7 s | 55.1 | 71.3 % | 0, 0 | 95 / 1 |
| B | 204.8 s | 29.9 / 34.1 / 36.9 s | 36.3 s | 52.8 | 71.3 % | 0, 0 | 95 / 1 |
| A | 394.6 s | 61.5 / 61.9 / 100.5 s | 68.2 s | 29.1 | 35.8 % | 29, 27 | - / 30 |
| B, `--snapshots 64` (room for all) | 208.3 s | 30.4 / 33.5 / 38.9 s | 36.9 s | 51.9 | 71.3 % | 0, 0 | 0 / 80 |

- 1.96x the whole run, half the first-token time: 32 entries now do what 64 did (194 s in the series above). Every
  later turn resumed (52 hits of 52 against 25), and B read 0.78M prompt tokens again against 1.75M.
- With room in the pool nothing changes: `alloc_snap` takes a free entry before any of the steps (B with 64: nothing
  dropped, nothing evicted; written and read tokens the same as the second B run, 10,810 and 781,978).
- Tests: `engine_snapvictim_tests` (CPU: the ranks, the entry kept per kind of client, what is never taken, and a
  model of the cache's bookkeeping with 12 agents on 8 slots and 32 entries: the old order resumes 38 of 60 turns at
  their point, the new one 60 of 60, with forks and with takeovers); `engine_hostcache_tests evict` (GPU: 4
  conversations of 3 turns on 8 entries, two with whole replies and two with cut ones: 17 entries dropped, only the 4
  older versions evicted, every later turn resumed at its previous turn header or later with the same tokens and
  state as the conversation alone).

## Prompt reading, where the time goes (2026-12-08, branch prompt-read)

`forward_tests prompt speed [n ..] [reps=N]` now also reads beyond raw/14's 11,738 tokens (the text repeats; the
context is sized for the longest read), so 32K and 128K reads can be measured. Serving set
(`NIBBLER_STAGE2=gdn,hc,head,attn_q,attn_k,attn_o,shared`), base b113120: 4,898 / 4,287 / 4,048 / 3,764 tok/s at
4,096 / 11,738 / 32,768 / 131,072 tokens (one session, 128K one read).

nsys of a 32K read (8 chunks of 4,096 rows; exclusive kernel time on the critical path, so PDL overlap is not counted
twice), ms per chunk, chunk 0 (positions 0-4K) and a late chunk (28-32K):

| part | chunk 0 | chunk 7 | note |
| --- | --- | --- | --- |
| routed experts (`ExpertFusedT`) | 186 | 223 | 44 % tensor pipe, issue-bound (below) |
| K8 tiles (GDN in/out, attn q/k/o) | 150 | 186 | ~65 TFLOPS |
| hc chunk read: prep / up / down / lo | 115 / 50 / 49 / 5 | 117 / 58 / 52 / 5 | prep DRAM-bound |
| `qsa prompt_sel` | 59 | 144 | selecting rows read 2,051 own cells each; flat above ~12K |
| `gdn scan` | 69 | 79 | 32 of 48 SMs |
| shared down + combine (`SharedDnT`) | 66 | 65 | reads the routed y (DRAM) |
| prod_round_rows (gdn/qsa outputs) | 17 | 17 | removed, below |
| `qsa score_prompt` + `select` | 7 | 54 | grows linearly with the context |
| rest (shared gate+up, dense BF16 tiles, PLE, qsa prep, router, ...) | ~60 | ~70 | |
| chunk wall time | 832 | 1,055 | |

- From chunk 2 on every kernel is ~20 % slower at once (clocks under sustained load), so long reads lose speed even
  where the work per row is constant.
- 32K and 128K add attention: `prompt_sel` (L2-bound, flat once every row selects) and `score_prompt` + `select`
  (linear in the context: ~1.4 ms per 1K of context per chunk; at 128K the last chunks spend ~180 ms there, about
  9 % of a 128K read on average).
- ncu, routed experts at 4,096 rows (kern_moe_tests prompt): tensor pipe 44 % active, issue 40 % of the slots with
  14.5 instructions per HMMA; stalls per issue: wait 2.5, barrier 1.7, math throttle 1.3. One K step of a warp
  (16 HMMA, 32 decode ops) runs ~230 instructions: the loader, ring and chain bookkeeping of tile_core dominate.

Done: GDN r and QSA u are written as bf16 rows by their own epilogues (`Layer::out16` in src/kern/gdn and src/kern/qsa),
so the chunk graph has no `prod_round_rows` pass and no f32 r/u buffer (64 MB). A/B, 3 interleaved rounds, medians:
4,096 tokens 4,922 -> 5,027 tok/s (+2.1 %), 11,738 4,726 -> 4,835 (+2.3 %), 32,768 4,380 -> 4,481 (+2.3 %).

Done (2026-12-09, branch pr-hc): the hc chunk read's prep no longer writes R' (up folds again and stores it), down and
up prefetch the next sub-chunk's R and y rows into L2, lo discards the z partials (src/kern/hc README "Chunk path").
Same bits. Per sub-chunk (nsys, no PDL) prep 92 -> 46 us, down 36.5 -> 46, up 36 -> 48, sum 168 -> 144; chunkspeed
E4M3 2,741 -> 2,300 us per 4,096-row read (-16 %). `forward_tests prompt speed 4096 32768`, serving set, A/B, 3
interleaved rounds, medians: 4,096 tokens 5,066 -> 5,181 tok/s (+2.3 %), 32,768 4,442 -> 4,635 (+4.3 %).

Tried and not kept (kern_hc_tests chunkspeed e4m3, 4,096 rows, base 2,663-2,772 us per read):
- prep of the next 256-row sub-chunk on a second stream beside down/lo/up (two workspaces, events): 2,970-3,045 us,
  slower (prep competes for the SMs and L2 with down and up).
- 512-row sub-chunks: 2,698-3,110 us, no gain.
- branch-free sigmoids in the up epilogue (gdn's `rcp_in_range`, same bits): no gain beyond noise.
- down with 32 x 16 warp tiles (8 warps): 2,651-2,688 us, within noise.

Left, with expected gains (per 4,096-row chunk of ~830 ms at 4K):
- tile_core main loop for the routed experts: done in part (2026-12-09, branch pr-moe: per-thread copy offsets, no
  per-step division or branch, two K steps per barrier; src/kern/moe README): 15.2 -> 11.7 instructions per HMMA,
  the kernel 9.70 -> 8.72 M cycles (-10 %), about 20 ms per chunk. End to end (stage-2 set, 6 rounds, 3 in each
  order, medians): 4,096 tokens 809.6 -> 805.1 ms, 32,768 7,332 -> 7,189 ms (+2.0 %); the pairs move by up to 5 %
  with the GPU clock. The K8 and BF16 tiles share the loop and stayed the same (ncu cycles). An mbarrier
  full/empty ring (all threads loading, or a producer warp) was tried and is slower (src/kern/moe README): the
  barrier stall is mostly a wait for data; deeper prefetch needs more shared memory than 2 CTAs per SM leave.
- long context: `score_prompt` is f32-FMA issue-bound (7 TFLOPS f32); `prompt_sel` streams K and V of a 64-cell
  chunk without overlap (K, then V into the same 32 KB); splitting each into two 16 KB halves (same mma order)
  would overlap loads with compute: maybe 20 % of prompt_sel (~30 ms per chunk above 12K).
- gdn scan on all 48 SMs (branch pr-gdn: +0.5 %, not merged) or overlapped with the out product: the overlap is done
  (2026-12-09, below).

Done (2026-12-09, branch pr-chunk): an 8,192-row chunk bucket (`kChunkBuckets`, `CoreOptions::prompt_chunk` 8,192).
Nothing in the kernels limited the chunk to 4,096: hc's read_chunk loops over 256-row sub-chunks with a fixed
workspace, qsa::prompt scores and selects in 256-row tiles, gdn::chunk scans the rows in place, moe_prompt and the
PLE/tap kernels take any ncap their scratch is sized for; only the score mode's control words had to grow (160 ->
320). Same bits: `prompt identity long` reads 11,738 tokens as 8,192 + 3,546 and as 37 + 8,192 + 3,509, equal to
the 32-row windows. Sub-graphs (reads interleaved with decode rounds) stay at 4,096 rows (`kPartChunk`): an
8,192-row part would take ~200 ms, twice the other slots' wait; the 8,192 bucket has no part graphs. A read that
runs alone (no other slot decoding) takes whole 8,192-row chunks; while others decode it takes 4,096-row chunks in
parts as before (`parallel interleave`, both builds twice: 21 writer rounds during the 8,192-token read, longest gap
96-113 / mean 79-90 ms either way).
- Memory: prompt scratch 0.93 -> 1.80 GiB (streams, rows, products, attention, PLE, MoE scratch: 148 KB per row);
  the device block at the server's settings (8 slots, ctx 196,608, KV 4 GiB, 32 snapshots, `batch_probe report`)
  27.84 -> 28.72 GiB of the 31.99 GiB share (1.0 GiB used by other processes at start). Graph nodes of the prompt
  chunks 19,902 -> 31,985, capture 0.31 -> 0.44 s.
- Speed (`forward_tests prompt speed`, stage-2 serving set + moe_y, base master 66df428 vs new, interleaved in both
  orders, medians of 3 reads per run; tok/s base -> new): 4,500 5,266-5,299 -> 5,502-5,583 (+4.5 %: one padded
  8,192-row chunk beats 4,096 + 404), 5,000 5,369-5,395 -> 5,602-5,621, 6,144 5,463 -> 5,686-5,709 (+4.3 %), 8,192
  5,565-5,570 -> 5,728-5,756 (+3.1 %), 11,738 5,061-5,078 -> 5,158-5,161 (+1.8 %), 16,384 5,059-5,072 ->
  5,194-5,584 (clocks); 4,096 unchanged (5,656-5,683 both). `prompt speed 4096 32768 131072`, 2 runs per build
  in both orders: 4,096 5,660 / 5,686 -> 5,689 / 5,615 (same), 32,768 5,222 / 5,260 -> 5,178 / 5,355 and two more
  pairs 5,169 / 5,338 -> 5,526 / 5,471 (medians of the 4: 5,241 -> 5,413, +3.3 %, the runs spread by 3 %), 131,072
  4,835 / 4,823 -> 4,946 / 4,942 (+2.4 %). Long reads gain less per chunk than 8K: their attention kernels
  (`prompt_sel`, `score_prompt`) work per row and do not amortise.
- Tests (serving set + moe_y): `prompt identity short long` 27 checks, `window` 17,968, `parallel` 22, all passed.
  Score mode reads 8,192-row chunks too: `gate_probe identity --stage` (serving set + moe_y, y-sized scratch) PASS,
  chat/13's 6,118 positions as one 8,192-row score chunk, every row equal to the decode windows' bits.
- The MoE prompt scratch sizes the routed y for f16 when moe_y is in the stage set (`moe_prompt_scratch(..., yfmt)`;
  f32 size without it and for the gate's stage-1 runs NIBBLER_GATE_NULL / NIBBLER_GATE_FAKEQ, which drop moe_y after
  the layout): 0.642 -> 0.392 GiB, device block at the server's settings 28.72 -> 28.47 GiB (0.63 GiB above master).
- Not tried: a 16,384-row bucket (another ~1.5 GiB, too tight for the 32 GiB share).

### GDN out_proj behind the scan (2026-12-09, branch pr-gdnov)

In `record_chunk` the GDN out_proj (K8 tiles in stage 2, BF16 tiles in stage 1) runs behind `gdn::chunk` through a
row gate (src/kern/prod README "Row gate", src/kern/gdn README "Out product behind the scan"): the scan publishes its
finished rows in `cgate` (30 x 64 words, zeroed once at layout), the product launches one CTA per tile in row order,
its first CTAs work on the 16 SMs the scan leaves idle, and its last CTA zeroes the words. Only chunks above
`k8_loop_rows` rows (K8) or 32 rows (BF16) are gated (the 64-row bucket's K8 slices wait for the whole scan, and the
scan then gets no words). `CoreOptions::gdn_gate` (default -1: on unless `NIBBLER_GDN_GATE=0`) switches it. Same
bits: `window` (17,968 checks), `prompt identity short long` (21 + 6), with the stage-2 set + moe_y and with the
default set (gdn in stage 1: the BF16 gated tiles), all passed.
- nsys (4K read, base master and new back to back): per GDN layer in_proj end to out_proj end 3,347 -> 2,807 us
  (scan 17.2 -> 19.1 us per token, out_proj on the critical path 7.8 -> 2.0, both 24.5 -> 20.6); chunk 713 -> 692 ms.
  The scan is slower because the clock steps down a few layers into the read (more SMs busy, more power), so the
  saving is about 4 us per token instead of the 5.8 the idle SMs promised.
- `forward_tests prompt speed 4096 32768`, stage-2 set + moe_y, master int23 (B) and new (N) in the order B N B N,
  then N B N B (another agent used the GPU between runs; the clocks drifted down during the session), tok/s:
  4,096: B 5,693 / 5,826 / 5,331 / 5,400, N 5,814 / 5,618 / 5,950 / 5,579; 32,768: B 5,374 / 5,382 / 5,148 / 5,171,
  N 5,412 / 5,428 / 5,787 / 5,243. Medians 4,096 5,547 -> 5,716 (+3.0 %), 32,768 5,273 -> 5,420 (+2.8 %); the
  neighbouring pairs at 32,768 (leaving out the pair across the drift) +0.7 to +1.8 %, at 4,096 -3.6 to +4.6 %:
  about +1-2 % at 32K, within the noise at 4K.

### PLE gather beside layer 0 (2026-12-16, built in 09588c7; measured only together with step 1, readgap4)

The PLE n-gram gather of a prompt chunk (16 random rows of the 19 GiB mapped table per row, page walks nearly
serial: about 13 ms per 8,192-row chunk, est. in docs/research/basalt-0.8-pipeline.md 4.3) sat on the critical path
between layer 0's MoE block and its PLE key product. It depends only on the ids, so `record_chunk` now forks it onto
a second stream right after the control copy (event `ple_ev.fork`, stream `ple_side`) and joins it (`ple_ev.join`)
right before the key product, the first reader of `cple_e`; layer 0 (hc read, GDN, MoE) runs beside it. The branch
runs `ple::gather_grid`, a persistent grid of 32 CTAs with 4 rows in flight per thread (src/kern/ple), so it takes
few CTA slots from layer 0's kernels; same hash, loads and conversion as `gather_rows`, same bits.
- Every chunk graph that holds layer 0 forks: whole chunks of every bucket, score chunks, the NVFP4 chunks
  (`nv4`) and the first part (l0 = 0) of part graphs; parts without layer 0 record nothing for it.
- Edges: the gather has a full edge from the control copy (no PDL across the event); the key product after the
  join is launched without PDL, so both of its parents end before it starts (one lost PDL overlap per chunk, a few
  us). The value product and the mix follow it in the PDL chain as before. `cple_e` is its own buffer; nothing in
  layer 0 reads or writes it (a scratch-aliasing change must keep it apart from layer 0's buffers).
- `NIBBLER_PLE_BRANCH=<n>`: CTAs of the branch's grid (default 32), `0` = the old in-line gather (one CTA per row on
  the main stream, PDL), for A/B runs. The side stream has the main stream's priority (graphs run their nodes at the
  launch stream's priority anyway, unless instantiated with per-node priority).
- Not measured on its own: `forward_tests prompt speed 4096 32768 131072` with `NIBBLER_PLE_BRANCH=0` against the
  default (A B B A) is still to run; est. +1 % (gather ~1.6 us per token). It is part of readgap4 (16K chunks, this,
  the dead end of layer 39, the snapshot inside the chunk: 4K +7.2 %, 32K +5.1 %, 128K +3.8 % against 0.3.0,
  docs/research/basalt-0.8-plan.md "Step-1 builds"); the readgap8 profile gives the gather 2.0 us per token of
  exclusive time. Identity (passed in 09588c7): `prompt identity short long`, `window`, `parallel`,
  `gate_probe identity --stage` (score chunks).

### Dead end of layer 39 (2026-12-16, built in 09588c7; measured only together with step 1, readgap4)

Nothing reads a prompt chunk's final streams. The next chunk starts from the embedding, the taps are layers 20-36,
PLE folds after layer 0, and the head runs only in score mode. So everything in layer 39 (an attention layer) after
its K/V writes is dead work: q, the attention output u, o_proj, the `hc_mlp[39]` read and the MoE block. A
`record_chunk` graph with `l1 == kLayers` and no score skips them: the whole chunk and the last part graph, K8 and
NVFP4 (`nv4`) chunks alike. Layer 39 still runs its hc read, the k, v and index-key products, and `qsa::prep` in its
KV-only form (`qn`, `iq`, `hist` null). That is the prep kernel `qsa::prompt` launches: the same K/V cells, raw index
keys (`rwin`, read by `qsa::commit`) and group keys. The pool, TAIL and GDN state the next chunk and decode read stay
bit-identical. Score graphs, the other part graphs, and every chunk while `NIBBLER_W4_HESS` collects run as before.
`NIBBLER_DEAD_TAIL=0` turns the skip off. Estimate: one MoE block, a half hc read, o_proj and one layer's prompt
attention of 40 layers, about 1.5-3 % of a read (more at long context). Not measured on its own (no A/B against
`NIBBLER_DEAD_TAIL=0` recorded); it is part of readgap4's +7.2 / +5.1 / +3.8 % (docs/research/basalt-0.8-plan.md),
and the identity set passed in 09588c7.

### Shared prompt scratch (2026-12-16, built in 09588c7; 1,137 MiB less at 16K chunks, same bits)

Chunk buffers that are never live at the same time now share one region, `prompt: shared scratch` in the start
report's budget (research note basalt-0.8-pipeline 4.5). Only addresses change, so the bits stay the same. A layer
in `record_chunk` passes through five phases in stream order. Every kernel touches activations only after its PDL
wait, and the gated out_proj's last CTA waits too, so the chain stays transitive. A phase therefore writes only after
the phase before it has ended.
- **read**: the attention hc read and its tap rows. Also the score chunks' final mixer read and head, and, before
  layer 0, the image rows' copy, which is queued on the stream ahead of the graph.
- **products**: the attention in-products. They write `cproj` and read `cx16` / `cq8`, or the MoE scratch's `xh`
  (NVFP4 q / k).
- **core**: `gdn::chunk` and out_proj, or `qsa::prompt` and o_proj.
- **MLP**: the MLP hc read and the MoE block.
- **PLE**: layer 0 only, after its MoE.

`share_plan` lays the region out and checks at every start that no two pieces live in the same phase share a byte.
If the check fails (for example, src/kern/moe carves its scratch in a new order), the start report says so and the
buffers stay separate. `NIBBLER_SCRATCH_SHARE=0` (read once at open) keeps the separate buffers of before, and so
does `NIBBLER_W4_HESS`, whose `hacc` reads `xb` and `hs`. Bytes per row with y as f16 (moe_y, the serving set):

| buffer | B / row | lives in | shares bytes with |
| --- | ---: | --- | --- |
| MoE `xb` | 4,096 | MLP | `qn` / `iq` / `sel`, `cple_V` |
| MoE `xh` | 4,096 | read (NVFP4 q / k), products, MLP | `qn` / `iq` / `sel`, `cple_V` |
| MoE plan words (`logits` .. `qdone`) | 1,126 | every phase (`cnt` stays zero between calls) | nothing |
| MoE tail (`spair`, `h`, `y`, `hs`, `xq`) | 44,128 | MLP | `cproj`, `cX`, `emb_x` |
| `cproj` (and `cple_K`) | 49,408 | products, core, PLE | MoE tail, `cX`, `emb_x` |
| `cX` (f32 tap rows, score head input) | 8,192 | read | `cproj`, MoE tail |
| `emb_x` (image rows) | 4,096 | from its copy to layer 0's read | `cproj`, MoE tail |
| `cqn` + `ciq` + `csel` | 20,480 | core (attention) | MoE `xb`, `xh`, `cple_V`; 12,288 lie before the MoE scratch |
| `cple_V` | 8,192 | PLE | MoE `xb`, `xh`, `qn` / `iq` / `sel` |
| **apart / region** | **143,814 / 71,014** | | **saves 72,800 B per row** |

- Saving: 8,192 rows 1,178 MB -> 582 MB (-596 MB, 0.56 GiB); 16,384 rows 2,356 MB -> 1,163 MB (-1,193 MB, 1.11 GiB).
  With y as f32 (the gate's stage-1 runs), the MoE tail is 76,896 B, `qn` / `iq` / `sel` fit behind `cproj` in it,
  and the saving is 78,080 B per row (0.64 / 1.28 GB).
- Expected budget at `--prompt-chunk 16384` (the start report of build readgap8: prompt buffers 3.30 GiB): `prompt:
  shared scratch` 1,163,484,416 B. `prompt: MoE scratch` and `prompt: image rows` disappear. `products` drops by
  `cproj`, `attention` by `qn` / `iq` / `sel`, `rows` by `cX`, `PLE` by `cple_V`. The prompt buffers total about 2.19
  GiB. The new start report line `prompt scratch: one shared region of ...` gives the region and the saving.
- Kept separate:
  - `cR`, `cY`, `cWv`: carried across layers and part graphs.
  - `cx16`, `cq8`, `cqs`: live with `cproj` in the read, products and core phases.
  - `crwin`: each attention layer's raw index keys, read by the commit at the chunk's end.
  - `cscores`, `chist`: sized for 256 rows.
  - `cple_e`: the PLE gather branch writes it beside the whole of layer 0.
  - Also `cple_ring`, `hc_cwork`, `cgate`, `stage_snap`, `taps_ring`.
- What a 16,384 bucket costs over 8,192 rows: before about 8,192 x 206.8 KB = 1.69 GB, now 8,192 x 134.0 KB = 1.10
  GB. The core phase sets the floor. At that point `cR`, `cY`, `cproj`, `qn` / `iq` / `sel`, `cx16`, `cq8`, `crwin`
  and `cple_e` are live together, about 134 KB per row. Going lower means fewer bytes there, for example BF16
  product outputs in `cproj` (research note 4.6).
- Tested in 09588c7: the identity set (`forward_tests prompt identity short long`, `window`, `parallel identity`,
  `cache` with k8, `gate_probe identity --stage`, `engine_media_tests`) passed; the commit gives the saving at
  `--prompt-chunk 16384` as 1,137 MiB (the 1,193 MB above). A run with `NIBBLER_SCRATCH_SHARE=0` is not recorded.

### BF16 streams in K8 prompt chunks (prompt_r16, 2026-12-16, built in c0b03a0, the server's default since 2026-12-20; measured: reads +4.9-5.2 %)

Item H1 of docs/research/basalt-0.8-hc-dense.md (plan step 2 A). Off by default: `CoreOptions::prompt_r16`,
`NIBBLER_PROMPT_R16=1`, the server's `--prompt-r16` (Settings::prompt_r16), `start-nibbler.ps1 -PromptR16` /
settings.json `"promptR16": true`. It needs prompt_k8 and changes only the K8 chunk graphs (reads of
`prompt_k8_min` tokens and more; score mode with `NIBBLER_SCORE_FORM=prompt`). Decode, windows, batch rounds, the
NVFP4 chunk graphs and score mode's decode form keep f32 streams and every bit.

A deliberate numbers change of the prompt form (the PyTorch model keeps R in BF16): the streams are stored as BF16
(`cR16`, rounded once RN at every store), the block outputs y are rounded to BF16 where they are read, and the
arithmetic stays f32. Every reader and writer of the streams and of `cY` in a K8 chunk graph takes the same form:

| buffer | writer | reader | format with prompt_r16 |
| --- | --- | --- | --- |
| `cR16` (in `cR`'s bytes) | layer 0's hc read (`kEmbed`, prep), every `kFold` hc read (up stores R'), layer 0's PLE mix (H') | every hc read (prep, up, the prefetch in down and up), the PLE mix; score mode's final mixer | BF16 |
| `cY` | GDN out_proj / o_proj (K8, A8, NVFP4 or K0 tiles), `moe_prompt` (the shared expert's epilogue) | the next hc read (prep and up) and layer 0's PLE mix, each through `bf16(y)` | f32 in memory, BF16 values where read |

- What crosses a border: nothing of R or y crosses a chunk's border (each chunk starts from the embedding, decode
  from its own rows; the taps read the f32 `mixed` rows in `cX`, the PLE ring holds N in f32). The part graphs of one
  chunk carry `cR16` and `cY` as they carry `cR`: the same buffers, outside the shared scratch region (share_plan
  unchanged).
- Size: with no NVFP4 chunk graphs (`prompt_k8_min` 0) and no score graphs on NVFP4, `cR` is allocated at BF16 size
  (-128 MB at 8,192 rows); otherwise (the serving default, `prompt_k8_min` 4,096) it keeps f32 size and the K8
  chunks use its first half. If prompt_k8 goes off after the layout, the start fails with a message instead of
  overrunning a BF16-sized buffer.
- y still goes to memory in f32: storing it as BF16 needs a BF16 epilogue in every producer above (src/kern/prod:
  the K8 / A8 / group tiles, the 1..32-row loop kernels the 64-row chunks use, which are also the decode kernels;
  src/kern/moe: the combine paths of `moe_prompt`). The readers already round it, so that step would change bytes,
  not bits: 4 of the ~36 KB per row and read saved, against the 32 KB that BF16 R saves now.
- To run: identity with it off (`forward_tests prompt identity short long`, `parallel identity`, `cache k8`,
  `kern_hc_tests`, `kern_ple_tests`): unchanged bits. With it on: `forward_tests prompt identity` (rows still do not
  depend on the chunk size) and the gate forced and free with `NIBBLER_SCORE_FORM=prompt NIBBLER_PROMPT_R16=1`
  (tests/gate/README.md); then the 32K read A B B A.
- Measured (2026-12-16, docs/research/basalt-0.8-plan.md "Step 2 results"): the gate against F passes (forced KLD
  < 2048 0.0172, 95 % bound 0.0200; dNLL -0.0196, S -0.0230); reads A B B A with `prompt_gdnc` on both sides
  +4.9-5.2 % (32K 6,982 -> 7,327). `cache k8` with it and `prompt_gdnc` on: 59/59. Kept as an option, off by default.

### Faster hyper-connection kernels in K8 prompt chunks (prompt_hc2, 2026-12-18, the server's default since 2026-12-20; measured: reads +3.9-4.6 %)

`CoreOptions::prompt_hc2` (1 / 0; -1 = the environment, `NIBBLER_PROMPT_HC2=1`), the server's `--prompt-hc2`
(Settings::prompt_hc2), `start-nibbler.ps1 -PromptHc2`, settings.json `"promptHc2": true`. It needs `prompt_r16` (the
start report says so otherwise) and sets `hc::Read::hc2 = hc::kHc2Level` on the hc reads of the K8 chunk graphs
(`hc_read` in `record_chunk`); nothing else changes, no memory. What the kernels do: src/kern/hc README "hc2": the
fold once in a row-wise prep that stores R', up without the fold and with the hardware's approximate exp2 and
reciprocal in the gates.
- Bits: the streams (R', what the PLE mix and the next read see) are prompt_r16's bits; the block inputs (mixed) and
  the injection weights differ in their last bits, which re-rolls the K8 form's rounding downstream like every other
  change of that form. Rows still do not depend on the chunking.
- Measured (2026-12-18, serving stage set with kv8, `prompt_r16` and `prompt_gdnc` on both sides):
  - `forward_tests prompt speed <n> ab=hc2` (the engine opened four times in one process, off on on off; the GPU's
    clock moved by up to 20 % between separate runs that day): 8K 7,655 -> 8,009 and 7,669 -> 7,986 tok/s (+4.6 %,
    +4.1 %), 16K 6,874 -> 7,144 and 6,853 -> 7,167 (+3.9 %, +4.6 %), 32K +2.9 %, +2.9 %, +6.5 % (three runs, the
    last with a drifting clock). 5-6 us per token.
  - Exclusive kernel time of the hc reads in the same process (nsys, 16K reads): 36.9 -> 30.3 us per token (prep 8.8
    -> 7.9, down 10.4 -> 10.8, lo 1.9, up 16.0 -> 9.9); hc over everything else 0.321 -> 0.262, which is +4.7 % of
    reading at an equal clock.
  - Gate in the prompt form (`NIBBLER_SCORE_FORM=prompt`, against F, cumulative bounds), off / on: forced KLD < 2048
    0.0106 (95 % bound 0.0129) / 0.0113 (0.0145), p99 0.100 / 0.103, top-1 decided 0.99795 / 0.99826, forced dNLL
    -0.0147 / -0.0103, free dNLL of the output positions -0.0064 (bound +0.0025) / +0.0034 (+0.0102), safe steps lost
    0.50 % / 0.43 %: both pass, the differences are the size of the K8 form's own re-roll.
  - `forward_tests prompt identity short` with `prompt_r16` and it on (`prompt_gdnc` off, whose reads depend on the
    cuts by design): 51 / 51; `cache k8` with all three on: 59 / 59.
- The user's speed test (2026-12-19, the installed release build of aad6926, the app's Prefill benchmark, 1M context,
  8 slots, kv8, `prompt_r16`, `prompt_gdnc`, `prompt_k4x2`, `prompt_a16`, every read on the K8 path, chunks of 16,384,
  and this option on): 4K 7,889 / 8K 8,246 / 16K 8,382 / 32K 8,298 / 64K 8,139 / 128K 7,614 / 192K 7,179 / 256K
  6,852 / 512K 6,359 / 1M 5,582 tok/s, mean 7,454; the run of 2026-12-17 without it (0.4.2, 4 slots): mean 7,048.
  The two runs are two sessions apart, so only the A B B A numbers above say what the option itself is worth.
- The switch in the app: Nibbler-App, branch pr-hc2 ("Faster hyper-connections while reading").

### GDN scan in chunked form (2026-12-16, built in 1e158b5, measured below; `prompt_gdnc`, the server's default since 2026-12-20)

docs/research/basalt-0.8-gdn.md R1, plan step 2 item C. Prompt chunks call `gdn::chunk_wy` instead of `gdn::chunk`
(src/kern/gdn README "Chunked form on tensor cores"): the delta rule 16 rows at a time on tensor cores, f16
operands, f32 sums, the state f32 in registers, every per-run intermediate in shared memory. Same `Layer`, so it
composes with the row-gated out_proj (progress words), out16 / out16_h and the snapshot inside the chunk (the state
after row k - 1 comes from the chunk form too, so decoding continues from it).
No new memory: no weight copy, no scratch (95 KB of shared memory per CTA).
- Switch: `CoreOptions::prompt_gdnc` (1 / 0; -1 = the environment), `NIBBLER_PROMPT_GDNC=1`, server `--prompt-gdnc`,
  `tools\start-nibbler.ps1 -PromptGdnc`, settings.json `"promptGdnc": true`. The start report says `prompt_gdnc: ...`
  when it is on. `NIBBLER_GDNC_SPLIT=1` makes the state operand hi + lo f16 halves (twice the state products).
- The K8 chunk graphs take it (`pk8` in `record_chunk`: reads of `prompt_k8_min` tokens and more, every bucket such a
  read uses; score graphs with `NIBBLER_SCORE_FORM=prompt`, so the gate measures it there). The NVFP4 chunks of
  shorter reads and score mode's decode form keep the serial scan, the windows' bits: as for K8 itself, a short read in
  another form changes the text written after it (on the speed test's new-code prompts the drafter kept 4.5 % fewer
  tokens per round with K8 short reads, `prompt_k8_min` above). With prompt_k8 off it does nothing (start report).
  In 1e158b5 .. f6361ae it ran in every chunk graph, the 64-row reads of the speed test's short prompts included.
- Not exact: a prompt read is then no longer the windows' bits (`prompt identity`, `gate_probe identity --stage`
  differ by design) and depends on where the chunks are cut. A snapshot point cuts a chunk, so a read with the prompt
  cache differs from a fresh one by rounding: `forward_tests cache k8` with it on reports other states (and, near ties,
  other greedy tokens) for 3 of its 59 checks; cached continuations and pass 2 agree. Off, nothing changes.
- Measured (2026-12-16): `kern_gdn_tests wy` passes (r, o, S and the snapshot's S within ~1e-3 relative of `chunk()`),
  18.7 -> 8.5 us per token for 30 layers at 4,096 rows. Gate against F (`NIBBLER_SCORE_FORM=prompt`): passes, alone
  (forced KLD < 2048 0.0157, 95 % bound 0.0181; dNLL -0.0173) and with `prompt_r16` (0.0170 / 0.0200; -0.0217);
  against S every K8-form change shows KLD ~0.012, the re-roll of the int8 activation rounding (hi + lo against one
  half shows the same), so that comparison does not judge a change. Reads A B B A (16K chunks, kv8, R16 on both
  sides): 4K 6,926 -> 7,173 (+3.6 %), 32K 7,068 -> 7,340 (+3.9 %), 128K 6,587 -> 6,926 (+5.1 %).
- `prompt_mz16` (the GDN in_proj writing m and z as f16 rows for the scan, 2026-12-16) was measured without gain (reads
  A B B A: no difference) at a cost in accuracy and removed the same day; `chunk_wy` reads the f32 m / z rows only.

### Prompt attention at 16 bits (prompt_a16, 2026-12-16, the server's default since 2026-12-20, acting with kv8 only)

docs/research/basalt-0.8-attention.md R2 for prompt chunks: the K8 chunk graphs (`pk8`, as prompt_gdnc; score graphs
with `NIBBLER_SCORE_FORM=prompt`) set `qsa::Layer::a16`, so kv8 rows that select run prompt_sel8's A16 form: q and P
rounded once to bf16, one mma per k-step, softmax on ex2.approx (src/kern/qsa README "A16"). Switch:
`CoreOptions::prompt_a16` (1 / 0; -1 = the environment), `NIBBLER_PROMPT_A16=1`, server `--prompt-a16`. It needs kv8
and prompt_k8 (start report `prompt_a16: ...`); decode, windows, the NVFP4 chunks and score mode's decode form keep
the exact form. Not exact by design: a long prompt read is then not the windows' bits (rows still do not depend on
the chunk size: one CTA per row). No memory. Measured (src/kern/qsa README "A16"): the kernel alone 0.85x at 32K,
0.94-0.95x at 128K; reads (`forward_tests prompt speed`, S + kv8 + R16 + GDNC, 8K chunks, five runs each side
interleaved, other agents' jobs between) 32K median 5,087 -> 5,014 ms (-1.4 %, mean -2.1 %), 128K no difference
visible through the heat noise (19.8-23.2 s); gate in prompt form passes forced and free.

## Several slots, M8 (2026-12-08, this Surface, through tools\gpu.ps1)

Total tok/s, 256 greedy coding tokens per request (`forward_tests parallel speed 1 2 4 8 code`; 16:
`batch_probe speed 16`), one session, before (M6 build) and after alternated three times, median of 3. The machine
sped up during the session (the M6 runs rose 100 -> 107 at 1 slot); the last two pairs alone give the same picture.

| at once | 1 | 2 | 4 | 8 | 16 |
| --- | --- | --- | --- | --- | --- |
| M6 | 100.2 | 162.0 | 217.2 | 257.0 | - |
| M8 | 106.6 | 173.2 | 253.8 | 333.8 | 406.3 |
| tokens per request-round (M8) | 2.88 | 2.94 | 2.93 | 2.75 | 2.04 |

At 16 at once 2.24 rows per slot-round are planned and 83.7 % of the offered drafts are kept (per request
68-96 %). What each part gave (`batch_probe speed 8 16`, same session): one drafter call instead of calls of 4
(8 slots: 4.9 ms instead of 6.4 for commit + round; 16 slots: 6.1 instead of 12.5) is most of the 8-slot gain;
`whole_prompt_max` 256 added about 20 % at 8 and 16 at once (275 -> 330, 328 -> 397), because 10 sub-graphs of a
short prompt cost each decode round a slice; per-slot-count costs gave 0 to +2 % (noise level).

Round time T(n, R) with the drafter block (`batch_probe rounds`, ms, median of 3): 1 slot x 1 row 20.8;
8 x 4 rows 56.0 (52.7 without the drafter); 16 x 1 row 49.2; 16 x 2 rows 63.5. A row costs 0.9-1.0 ms at 8-16
slots, against 0.3-0.6 ms for one slot, so a 64-row bucket buys rows at about 1 ms each. Estimate for 16 slots: 16 x 2
rows = 63.5 ms for 16 x 2.04 tokens (0.51 tok/ms); 16 x 4 rows about 63.5 + 32 x 0.9 = 92 ms for 16 x ~2.9 tokens
(the tokens per request-round of 4-row slots above), 0.50 tok/ms: break-even. At 8 slots 8 x 4 rows already fill
32. hc, moe, head, ple and accept would also need more than 32 rows. Not done.

16 slots fit with the server's sizes (KV 4 GiB, 524,288 context, 32 snapshots; the draft scratch grows to 187.7 MB).

### Bigger chunks in thinner parts (2026-12-16, built in 09588c7 / readgap8; interleave measured, far guard not)

A read beside decoding slots used to take 4,096-row chunks in 10 parts of 4 layers, so it paid a chunk's fixed cost
F (~40-50 ms: one weight pass and the per-layer serial tails) per 4,096 rows instead of per 8,192 (or 16,384). Now a
chunk read in parts takes the largest bucket within today's part size in rows x layers (`kPartRowLayers` 16,384 =
4,096 x 4) and cuts it into parts of n layers: 8,192 rows x 2 layers (20 parts), 16,384 x 1 (40 parts) when that
bucket exists (`prompt_chunk` 16,384). Bigger chunks cost less per row, so a part should take a little less than
today's (est. ~70 ms for 2 layers of 8,192 rows, ~65-95 ms for one of 16,384) while the read pays F half (a quarter)
as often: est. +2.5-3 % (8,192) / +4-5 % (16,384) reading speed while others decode (research note
basalt-0.8-pipeline 4.4). Smaller buckets (a read's last chunk) get parts of up to 10 layers in the same budget
(4,096: 4 layers, 1,024 / 256 / 64: 10). Bits unchanged: a part is a cut of the same node sequence, the chunk size
changes no bit (A1), and no chunk buffer is shared with the windows.
- `CoreOptions::part_layers` / `NIBBLER_PART_LAYERS=n` (read once at open): n layers per part, the chunk the largest
  bucket with rows x n <= 16,384 (n 2 with a 16,384 bucket: 8,192-row chunks). Any n from 1 to 40 works (the last
  part may be shorter: layers [p n, min(40, (p + 1) n))). 0: the layout before (4,096 x 4). Default 16,384 /
  `prompt_chunk` (8,192: 2, 16,384: 1). The start-up report names the layout.
- Single-layer parts near the end of a long context: an attention layer's scores and selection grow with the
  context per row, and one attention layer of 16,384 rows at ~128K positions is estimated at ~120 ms against
  ~90-95 ms for today's 4-layer part. A chunk whose end would lie beyond `kPartFarPos` (65,536; `NIBBLER_PART_FAR`,
  0: never) takes the next smaller bucket instead (8,192 x 2, whose part graphs exist anyway). An unmeasured guard:
  measure the writers' gap of a read beyond 64K with and without it, drop it if it does not pay.
- Cost: part graphs for every bucket up to the part chunk. Against before: + the 8,192 bucket's nodes once more
  (~12,000, ~0.13 s capture by the pr-chunk numbers), + ~23,000 for a 16,384 bucket (~0.25 s, est.), - a few dozen
  nodes in the small buckets (4 parts instead of 10). No scratch: parts use the chunk's buffers. Graph memory of
  the nodes is unmeasured (est. tens of MB).
- The last part (l1 = 40) runs the QSA commit (and layer 39's dead-end skip); the part holding layer 0 runs the PLE
  (and its branch): `record_chunk(rows, l0, l1)` is unchanged, the parts only choose other layer ranges.
- Measured (readgap8, docs/research/basalt-0.8-plan.md): `forward_tests parallel identity` PASS 22; `parallel
  interleave` with 8,192 rows 1,453 ms (new layout) against 1,471 ms (old), the writers' gaps the same. Still to
  run: 1 and 2 layers with a 16,384 bucket, A B B A, and a read beyond 64K beside a writer for the far guard.

### Several slots, batch-tp (32 slots)

Where a round's time goes (nsys, stage set `gdn,hc,head,attn_q,attn_k,attn_o,shared`, the speed test's shape:
identical requests, T 1 / top-p 0.95 / top-k 20 / seed 42, `batch_probe same`):

| at once | rows | round ms | MoE | dense 8-bit products | hc | GDN window | GDN commit | head | drafter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | ~29 | 45.4 | ~16 | 7.5 | 3.0 | 1.9 | 4.3 | 2.2 | 4.4 |
| 16 | ~32 | 53.7 | 22-24 | 8.2 | 3.9 | 6.5 | 4.9 | 2.2 | 5.2 |
| 32 (32 slots x 1 row) | 32 | 58.7 | 22.5 | 8.7 | 3.7 | 17.2 (in place) | - | 2.1 | - |

The MoE is bound by the expert union (about 86 experts per layer at 32 rows of the same text), the GDN by its
f32 state (2.1 MB per layer and slot, read by the window and read + written by the commit: 3 passes per drafted
slot and round). Host gaps between rounds are 47-84 us. A 32 x 1-row round gives about as many tokens per ms as
16 x 2 rows, so 32 slots pay only a little: the gain is that 17..32 requests no longer wait in the queue.

What changed:
- `kMaxWindowSlots` 32 (QSA slot table `kQsaSlots` 32: slots and leaves never exceed the 32 rows).
- At most 16 drafted slots per window (`kDraftSlotsPerCall`, one `draft_round` call). `Batch` gives the drafter
  block to the first min(16, 32 - slots) drafted slots and none when fewer than 3 rows are left
  (`kMinDraftRows`): a block for one extra row costs more than it adds. Up to 16 slots nothing changes.
- 16-bit rows in rounds of 16 and 32 rows (`kX16Rows`): hc's window read writes the mixed rows as bf16/f16
  (`Read::mixed_bf16`/`mixed_f16`, as `read_chunk`), GDN and QSA outputs are rounded once by `prod_round_rows`,
  and the products take XFmt::x16 (half the bytes of f32 rows per tile pass). Same bits (A1).

Total tok/s, `batch_probe same 1 2 4 8 16` and `same 32 64` (512 tokens each, kv=2, the stage set above), before
(master 2fabd49, at most 16 slots) and after alternated three times, median of 3:

| at once | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| before | 143.0 | 242.9 | 354.0 | 440.1 | 511.6 | 510.6 | 506.3 |
| batch-tp | 143.1 | 244.7 | 360.7 | 450.3 | 524.7 | 525.5 | 526.2 |
| change | +0.1 % | +0.7 % | +1.9 % | +2.3 % | +2.6 % | +2.9 % | +3.9 % |

Rounds of 8-16 rows and more gain from the 16-bit rows (8 at once: 45.2 -> 44.2 ms per round); 32 and 64 at once
from the 32 slots (59.6-60.1 ms rounds of 32 x ~1.03 tokens instead of 56.8-57.9 ms of 16 x 1.89, and no queue).

Not done (estimates from the profiles above): a 64-row window (32 x 2 rows, +13-17 % at 24 and more at once at
best; hc, moe, head, ple, accept and the drafter beyond 32 rows). The lazy GDN commit: done, below.

### Lazy GDN commit (2026-12-08, branch lazy-gdn)

A drafted round used to pass over a slot's f32 GDN state three times per layer: the window kernel read it, then a
commit pass (30 `gdn::commit` kernels after the accept) read and wrote it for the kept rows. Now the slot's next window
replays the kept rows before its own (src/kern/gdn README "Lazy commit"): two passes, and no commit kernels.
- Staging is double-buffered (`Layer::stage_b`, +55.3 MB: 30 layers x 32 rows x 57,600 B). Window n stages its rows
  in buffer `stage_buf ^ 1`; after it, `stage_buf` flips and the kept rows of every non-in-place decode slot wait
  there: `SlotState::pkeep`, `prow0`, `palt` (the second kept row's offset: 1, or the taken leaf's `W + taken - 1`).
  `fill()` writes them into the slot's `gdn::Slot`; the window replays them first.
- Invariant: every pending row comes from the last window. `fill()` gives every slot with pending rows that is not in
  the window an entry of its own with no rows (a flush entry: the window kernel only commits them); with no free entry
  (more than 32 slots) it flushes them first. Prompt chunks, the ring commit and score chunks do not touch the staging.
- `flush(s)` (s = -1: all): a graph of 30 window kernels on `FlushControl` entries. Called before anything reads the
  state directly: `snapshot_save` (so cache saves and the end of a request), `fingerprint`, `save_state`, a prompt
  read or score of the slot (`job_start`: the chunk kernel reads S and hist), `profile`. `reset`, `resume` and
  `restore_state` drop the pending rows (the state is replaced).
- The drafter, the accept and the QSA, PLE and DFlash ring commits do not read the GDN state; the draft tree's taken
  leaf is the `palt` offset. Bits: the replay is the commit's step on the same staged rows (A1/A2): every identity test
  passes unchanged.

Where a decode round's time goes, before (master 11296a2) and after, nsys, `batch_probe same N tokens=512`, the stage
set above, exclusive kernel time on the critical path, median over all decode rounds of the run (ms):

| at once | round base | GDN window + commit base | round lazy | GDN window lazy | GDN saved | share of the round |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 19.55 | 0.22 + 0.59 | 21.48 | 0.39 | 0.42 | 2.1 % |
| 2 | 24.64 | 0.81 + 1.25 | 23.51 | 1.19 | 0.87 | 3.5 % |
| 4 | 32.15 | 1.39 + 2.32 | 27.55 | 2.25 | 1.46 | 4.5 % |
| 8 | 43.64 | 2.81 + 4.26 | 41.63 | 4.46 | 2.61 | 6.0 % |

The two runs of each row were minutes apart and the machine's speed drifts (the other families moved by up to 10 %
between them), so only the GDN columns compare. Base at 1 / 2 / 4 / 8 at once: MoE 7.2 / 8.2 / 11.3 / 17.7 ms, 8-bit
dense products 4.9 / 5.6 / 5.7 / 6.1, head 2.1 / 2.4 / 2.5 / 2.5, drafter block + ring + QSA commit 1.9 / 2.5 / 3.9 /
4.4, hc 1.5 / 2.5 / 2.6 / 3.6, GDN prep 0.2-0.4, attention 0.2-1.0. The lazy window moves its state at 220-240 GB/s
from 2 slots on (2 x 2.2 MB per slot and layer), close to the 272 GB/s the GPU reads: hiding the scan's latency
better (more than one CTA per SM) has little left to win there; at one slot the replay runs before
`griddepcontrol.wait` and overlaps the products before it.

Speed, base (master 11296a2) vs lazy, the stage set above, interleaved runs through tools\gpu.ps1, medians.
`batch_probe same N tokens=512`, ms per round and tok/s:

| at once | quiet hour (4 runs each): base | lazy | gain | busy hour (8 runs each): base | lazy | gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 20.30 ms, 144.6 tok/s | 20.00 ms, 147.0 | +1.6 % | 20.6 ms, 143.5 | 20.6 ms, 143.3 | -0.1 % |
| 2 | 23.30 ms, 248.3 | 22.90 ms, 252.8 | +1.8 % | 23.4 ms, 247.4 | 23.2 ms, 248.5 | +0.5 % |
| 4 | 30.15 ms, 365.1 | 29.40 ms, 374.8 | +2.6 % | 30.3 ms, 363.5 | 30.3 ms, 363.5 | 0.0 % |
| 8 | 43.70 ms, 454.6 | 41.90 ms, 474.5 | +4.4 % | 44.2 ms, 450.2 | 42.5 ms, 466.9 | +3.7 % |

In the quiet hour the runs of a kind were within 0.1 ms per round of each other and lazy won every pair; in the busy
hour the second run of each pair was the slower one by up to 5 %, whichever build it was. The quiet gain is below the
nsys estimate (0.3 / 0.4 / 0.75 / 1.8 ms of 0.42 / 0.87 / 1.46 / 2.61 ms saved in GDN kernels); a back-to-back nsys
pair at 4 at once showed the other families 2-5 % slower in the lazy runs, within the drift, not pinned down. Padding
the staging so every later buffer keeps base's 2 MB alignment changed nothing. `forward_tests drafted m5` (4 runs
each, tok/s with drafting): chat/03_code_python 222.0 -> 224.2 (+1.0 %), chat/01_prose_story 96.2 -> 97.6 (+1.5 %),
copy/01_prose_english 678.1 -> 666.9 (-1.7 %: 23 rounds in 0.65 s, one slow run moves it; in that run drafting off
was slow too), total 213.3 -> 214.2. `think_probe N gen 1500` (4 runs each): prompt 0 124.3 -> 130.1 tok/s (+4.6 %),
1 136.7 -> 139.6 (+2.1 %), 2 137.3 -> 139.2 (+1.3 %). Device memory +0.052 GiB (8 slots, 512K context: 24.859 ->
24.911 GiB of the 32 GiB share).

### Round tail (2026-12-08, branch round-tail)

Where a decode round's time goes outside the MoE, base (master c66bc1b), nsys, `batch_probe same N tokens=512`, the
stage set above, exclusive kernel time on the critical path, median over the decode rounds (ms):

| at once | round | MoE | 8-bit dense | head | after the accept (drafter, rings, QSA commit) | hc | GDN window + prep | attention | bf16 dense | other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 21.45 | 8.00 | 5.45 | 2.28 | 2.07 | 1.73 | 0.45 + 0.28 | 0.26 | 0.55 | 0.26 |
| 2 | 21.89 | 7.53 | 5.24 | 2.15 | 2.09 | 2.40 | 1.15 + 0.20 | 0.31 | 0.51 | 0.33 |
| 4 | 27.57 | 10.22 | 5.46 | 2.20 | 2.96 | 2.58 | 2.24 + 0.19 | 0.52 | 0.53 | 0.41 |
| 8 | 41.57 | 17.79 | 6.19 | 2.37 | 4.24 | 3.82 | 4.47 + 0.44 | 0.97 | 0.57 | 0.60 |

After the accept, the drafter's own products dominate: the candidate screen (NVFP4 copy of the head, 286 MB) took
1.16 ms at 1 slot (at its byte model) but 1.50 ms at 4 and 2.0 ms at 8, and the block's gate|up / down / fc products
read their 16-64 f16 rows from L2 once per weight tile. `draft_prod_rows` (src/kern/draft "Many-row products") stages
the rows in shared memory once per CTA with prod()'s bits, and the engine writes the drafter taps as f16 (the NVFP4 fc
rounds them so anyway), so its commit's fc goes the same way. No output bit and no draft changes (every product keeps
prod()'s bits; kern_draft_tests rows / check, `draft_probe chat/03_code_python 160` dumps equal).

The same profile with round-tail (ms; the 1-slot run caught a fast phase of the GPU: every family, MoE 8.00 -> 7.19
included, ran about 10 % faster, so only its shares compare):

| at once | round base / new | after the accept base / new | its share base / new | MoE base / new |
| --- | ---: | ---: | ---: | ---: |
| 1 | 21.45 / 19.18 | 2.07 / 1.88 | 9.6 % / 9.8 % | 8.00 / 7.19 |
| 2 | 21.89 / 21.92 | 2.09 / 2.08 | 9.5 % / 9.5 % | 7.53 / 7.56 |
| 4 | 27.57 / 27.14 | 2.96 / 2.40 | 10.7 % / 8.8 % | 10.22 / 10.27 |
| 8 | 41.57 / 40.72 | 4.24 / 3.43 | 10.2 % / 8.4 % | 17.79 / 17.93 |

At 4 at once the screen went 1.50 -> 1.16 ms (8 at once: 2.00 -> 1.30), the commit's fc 133 -> 46 us, gate|up 96 -> 67
us and down 55 -> 39 us per layer. At 2 at once the drafter graph is the 4-slot tier with 16 live rows: the products
run the 32-row variant (its staging and registers sized for 32), and in the round they gained only the fc (74 -> 46
us); gate|up stayed at 60 us although alone it runs 45 -> 32 us at 16 rows (in the round every product runs 30-50 %
slower than alone; not pinned down). At 1 slot gate|up and down gain 5-10 us per layer.

Speed, base (master c66bc1b) vs round-tail, the stage set above, interleaved runs through tools\gpu.ps1, 3 runs each,
medians (paired: geometric mean of the per-run ratios). `batch_probe same N tokens=512`:

| at once | base | new | gain |
| --- | ---: | ---: | ---: |
| 1 | 20.2 ms, 145.8 tok/s | 20.2 ms, 145.8 tok/s | 0.0 % |
| 2 | 23.1 ms, 250.2 | 23.0 ms, 251.2 | +0.4 % (paired +0.2 %) |
| 4 | 29.7 ms, 371.1 | 29.2 ms, 377.2 | +1.6 % |
| 8 | 42.3 ms, 469.6 | 41.7 ms, 477.1 | +1.6 % |

`forward_tests drafted m5` (tok/s with drafting): chat/03_code_python 224.3 -> 224.6, chat/01_prose_story 97.6 ->
97.5, copy/01_prose_english 682.0 -> 681.5, total 215.6 -> 215.9 (1 slot: within noise). `think_probe N gen 1500` with
NIBBLER_SPEC=rs: 141.9 -> 149.4, 129.0 -> 129.0, 139.3 -> 128.4 tok/s, but these move with the number of rounds
(the rs stream is drawn, so its text and its rounds vary from run to run of one build: 528-565 rounds for prompt 2
of base); per round they are 19.80 -> 20.05, 19.69 -> 19.75, 19.73 -> 19.64 ms, i.e. unchanged at 1 slot.

What is left outside the MoE, by expected gain: the hc window kernel (latency-bound at 16-32 rows: 26 us at 1-8 rows,
45 us at 32 against a 15.6 us byte floor; up to 0.5 / 1.1 / 2.0 ms at 2 / 4 / 8 at once if it reached its floor);
gate|up of the drafter at 48-64 rows (5-8 slots) with the chain tree inside the CTA (~0.3 ms at 8); the head
selection's chunk pass fused into the screen product (~0.2 ms at 8, ~0.06 at 4); the drafter commit on a forked graph
branch next to the block (~0.1-0.2 ms).

### MoE decode near the memory bound (2026-12-08, branch moe-decode)

The decode MoE (src/kern/moe README "Decode against the memory bound") ran at 80-91 % of its byte bound: every
kernel one CTA per SM (a barrier id in a register reserves all 16 named barriers), the routed experts reading x as
f32 rows, and a top-k kernel that looped over all pairs per expert. Now the routed kernels and the shared down run 2
CTAs per SM, the routed gate+up reads x as f16 rows written once per call, and the top-k groups with
`__match_any_sync`: 87-94 % of the bound, MoE per round 7.72 / 8.37 / 10.93 / 17.52 -> 7.37 / 8.02 / 10.07 / 15.78 ms
at 1 / 2 / 4 / 8 at once (nsys). Same bits: every identity test passes unchanged. `Core::last_experts` reads the
top-k kernel's `nexp` (distinct experts) instead of the job count (equal with jobs of up to 32 pairs).

Speed, base (master c66bc1b) vs new, the stage set above, interleaved runs through tools\gpu.ps1, medians.
`batch_probe same N tokens=512` (6 runs each), ms per round and tok/s:

| at once | base | new | change |
| --- | ---: | ---: | ---: |
| 1 | 20.2 ms, 145.8 tok/s | 19.9 ms, 148.1 | +1.5 % |
| 2 | 22.9 ms, 251.8 | 22.9 ms, 253.1 | +0.5 % |
| 4 | 29.6 ms, 372.2 | 28.9 ms, 381.4 | +2.5 % |
| 8 | 42.1 ms, 472.2 | 40.3 ms, 492.6 | +4.3 % |

At 2 at once the pairs went both ways (-2.5 to +0.5 ms per round); nsys shows the round 21.93 -> 21.62 ms (MoE 7.53 -> 7.21).
`forward_tests drafted m5` (3 runs each, tok/s with drafting): total 216.7 -> 217.9 (+0.6 %), chat/03_code_python
225.8 -> 220.4, chat/01_prose_story 98.1 -> 99.3, copy/01_prose_english 685.0 -> 707.5. `think_probe N gen 1500`
with NIBBLER_SPEC=rs (3 runs each; sampled, so rounds and kept drafts differ from run to run): prompt 0 147.7 ->
138.2 tok/s, 1 127.1 -> 129.0, 2 140.3 -> 138.0 (geometric mean of the pairs +1.3 to +2.2 %): within the noise.

### Dense products with several CTAs per SM (2026-12-08, branch dense-bar)

The 1..32-row dense products (`prod()` for BF16 / NVFP4, `prod8()` for K8) had their chain-sum barrier id in a
register, which reserves all 16 named barriers: one CTA per SM. They now use constant ids (src/kern/prod README
"Barriers"), and `ProdLaunch::sm` / `Prod8Launch::sm` choose one CTA per SM or as many as fit, by measurement. Alone,
small matrices gain a lot from several CTAs (K8 k_proj +9-35 %, NVFP4 drafter-size matrices +46-98 %) and large ones
lose (BF16 8192x2048 -12 %), so large BF16 and K8 matrices keep one CTA per SM. Only in the 32-row bucket (4 and 8
at once) do the K8 matrices of 8,192 rows and more (GDN in_proj, q_proj) run one group per CTA with several CTAs
per SM. In the round the 2048x4096 K8 matrices were slower that way (35 -> 51-53 us per call), although alone they
gain, so they stay.

nsys, `batch_probe same 8 tokens=512`, the stage set above, two interleaved pairs: 8-bit dense products 6.20 / 6.17
-> 5.90 / 5.88 ms per round (GDN in_proj 120 -> 113 us per call), round 38.82 / 38.86 -> 38.48 / 38.45 ms. At 1 at
once the small products after q_proj (k_proj, v, index key) now run beside it: q_proj 64 -> 78 us, the small ones
6 -> 3 us per call, the same sum per round. Same bits: every identity test passes unchanged.

Speed, base (master 9cf65f9) vs new, the stage set above (think_probe also NIBBLER_SPEC=rs), 4 interleaved rounds,
medians and the geometric mean of the paired ratios. Other agents built on the CPU meanwhile: single runs of either
build were up to 8 % slow (`same 1` 134.5-149.3 tok/s for base, 138.1-148.4 for new).

| test | base | new | median | paired |
| --- | ---: | ---: | ---: | ---: |
| `same 1`, ms per round / tok/s | 20.1 / 146.8 | 20.1 / 146.6 | -0.1 % | +0.4 % |
| `same 2` | 23.4 / 247.6 | 23.0 / 251.0 | +1.4 % | +0.8 % |
| `same 4` | 29.9 / 368.4 | 28.6 / 384.9 | +4.5 % | +2.6 % |
| `same 8` | 41.7 / 477.1 | 39.6 / 501.9 | +5.2 % | +3.4 % |
| `drafted m5` total, tok/s | 215.0 | 211.8 | -1.5 % | 0.0 % |
| m5 chat/03_code_python | 225.3 | 223.7 | -0.7 % | +0.5 % |
| m5 chat/01_prose_story | 97.0 | 94.0 | -3.2 % | -1.1 % |
| m5 copy/01_prose_english | 676.0 | 711.0 | +5.2 % | +4.7 % |
| think_probe 0 / 1 / 2, tok/s | 143.2 / 123.7 / 139.2 | 137.2 / 125.3 / 137.8 | -4.2 / +1.3 / -1.0 % | -3.6 / +2.3 / +1.9 % |

At 1 and 2 at once the change is within the noise (as nsys says: the bytes did not change, they only moved between
neighbouring kernels). At 4 and 8 at once the 32-row bucket gains, by nsys about 0.3 ms per round (~1 %); the A/B
pairs say +2.6 / +3.4 %, more than nsys, so part of that is likely noise.

### Expert-aware row trimming: does not pay (2026-12-09, branch pr-trim)

The idea (docs/research/decode-techniques.md item 5, HybridSpec's router boundary): after an early router, cut the
trailing draft rows whose new experts cost more than their chance is worth. Measured offline first, so nothing was
built. `NIBBLER_TRIM_STATS=<file>` (measurement, off by default) taps every row's 8 experts of all 40 layers after
each MoE call into mapped memory (`Core::expert_stats`), makes the Generator offer all 7 DFlash drafts (match mode),
and appends per round the rule's own count d*, the accepted drafts, the calibrated chances c_j and the experts.
Replay: tokens = min(accepted, d) + 1; round time = the `RoundCost` prior table plus 6.7 us (1.77 MB at 265 GB/s)
per (layer, expert) of this round's union above the mean union for its row count. Stage set
`gdn,hc,head,attn_q,attn_k,attn_o,shared,moe_y,dense_a8,moe_a8`, greedy, `forward_tests drafted m5 dflash` (243
rounds) and `drafted chat dflash` (278 rounds):

| row j | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| m5: new experts per layer (sd) | 4.21 (0.86) | 3.51 (0.83) | 3.18 (0.93) | 2.95 (0.93) | 2.72 (0.98) | 2.48 (0.96) | 2.28 (0.95) |
| m5: row emitted / calibrated chance | 0.69 / 0.70 | 0.48 / 0.52 | 0.40 / 0.43 | 0.37 / 0.38 | 0.32 / 0.35 | 0.31 / 0.32 | 0.27 / 0.29 |
| m5: new experts, row emitted / not | 4.33 / 3.93 | 3.65 / 3.38 | 3.46 / 3.00 | 3.08 / 2.87 | 2.75 / 2.70 | 2.49 / 2.47 | 2.32 / 2.27 |
| chat: new experts, row emitted / not | 4.43 / 3.99 | 3.90 / 3.53 | 3.71 / 3.29 | 3.58 / 2.95 | 3.16 / 2.75 | 3.06 / 2.55 | 3.11 / 2.36 |

| rule (replayed tok/s) | m5 | chat |
| --- | ---: | ---: |
| the E/T rule as served (d*) | 138.2 | 96.5 |
| E/T + cut by the round's exact expert union of all 40 layers (oracle, free) | 138.4 (+0.2 %) | 96.8 (+0.3 %) |
| E/T + cut by layers 0 / 0-1 / 0-3 / 0-7 (rest extrapolated, best fit) | 0.0 / 0.0 / 0.0 / 0.0 % | 0.0 / -0.1 / 0.0 / -0.1 % |
| offer 7, cut by the oracle | +0.1 % | +0.1 % |
| offer 7, cut by layer 0 | -0.6 % | -0.7 % |

At 9.5 us per (layer, expert) instead of 6.7 the oracle reaches +0.5 %. Why: the spread of a row's new experts
(sd about 0.9-1.1 per layer, ±0.25 ms) is small beside the spread of its chance, which the E/T rule already uses;
rows that are accepted touch more new experts than refused ones (a cut by experts hits the wrong rows); and early
layers predict the round's union poorly (r = 0.50-0.56 from layer 0, 0.71-0.80 from layers 0-7). HybridSpec's x1.06
is against a fixed draft count, which the E/T rule already beats. Not worth a device kernel; nothing changed in serving.


### Tree cut after layer 5: does not pay (2026-12-17, study only, nothing in serving)

The idea (ALDRISE's "20 to 10", `<ref>\web\aldrise\notes\speculative.md` idea B): offer a wide
draft tree, run every row through layers 0-4, let a small trained model score the rows from the target's layer-5
state, and run only the best rows through layers 5-39. Exact (a dropped row can only not be accepted). Studied
offline in two steps; step 3 (building it) was not reached. Data: only the repo's own 16 coding tasks
(`batch_probe` kTasks, thinking off, greedy, 512 tokens each) and the model's output for them.

- **Step 1, the bound** (`tools/treecut/oracle.py`, input `batch_probe lattice`: the drafter's full selector lattice,
  7 x 16 candidates x 16 predecessors, at every reply position). Round time: `batch_probe rounds 15 slots=1`, server
  stage 2, with the drafter block: 1 / 2 / 3 / 4 / 6 / 8 / 12 / 16 / 32 rows = 11.4 / 13.1 / 14.2 / 15.2 / 17.1 / 19.0
  / 22.9 / 25.2 / 35.0 ms. A cut round of N rows keeping K costs T(K) + 5/40 (T(N) - T(K)). Trees are best-first by
  the lattice's cumulative probability. Sequential replay, 8,192 tokens:

  | policy | tokens/round | full rows | ms/round | tok/s |
  | --- | ---: | ---: | ---: | ---: |
  | A13 chain (today's greedy rule) | 3.57 | 5.27 | 16.35 | 218.5 |
  | chain of 7, perfect cut | 3.70 | 3.70 | 15.17 | 243.9 (+11.6 %) |
  | tree 8 / 12 / 16 / 24, no cut | 4.03 / 4.34 / 4.52 / 4.69 | all | 19.0-30.1 | -2.8 / -13.3 / -18.0 / -28.8 % |
  | tree 8 / 12 / 16 / 24, perfect cut (keeps exactly the accepted path) | same | 4.0-4.7 | 15.5-17.5 | +18.7 / +21.8 / +23.4 / +22.5 % |
  | tree 16, perfect cut but always keeping K = 6 / 8 rows | 4.10 / 4.52 | 6 / 8 | 18.1 / 19.8 | +3.8 / +4.6 % |

  With 0.3 ms per cut round for the predictor and compaction: +16.8 / +19.6 / +21.3 % (tree 8 / 12 / 16); a cut after
  layer 10 instead of 5: +15 %. So the bound passes the +8 % gate, but almost all of it comes from keeping *fewer*
  rows than today (the rows that will be refused), not from wider trees: half of it (+11.6 %) is already in the plain
  chain, and a perfect predictor that must keep a fixed K gains only 4-5 %.
- **Step 2, the predictor** (`tools/treecut/train.py`, input `batch_probe cutdata`, NIBBLER_CUT_TAP=5): at every 2nd
  position the best-first tree of 16 rows, each root-to-leaf path run as a window from saved state (5.5 paths per
  tree; the replies equal the plain run token for token), and `mixed` of layer 5's attention read kept for every row.
  4,096 trees, 61,440 nodes, 31,323 with the parent accepted (52.8 % of them accepted). Model: P(node accepted | parent
  accepted) from the drafter's numbers (log p, rank, siblings, depth, parent's cumulative prior; "prior", logistic) or
  with the layer-5 rows of the node and its parent (RMS-normed, PCA 32-128, [parent, node, product] or [product,
  difference], MLP 16-64 hidden; "learned"), 4-fold cross-validation by task, early stopping on held-out tasks. The
  round rule: keep the K rows (closed under ancestors) that maximise E / T_cut(K, N).

  | | AUC (parent accepted) | tree 8 | tree 12 | tree 16 |
  | --- | ---: | ---: | ---: | ---: |
  | oracle (perfect predictor) | 1 | +13.0 % | +15.6 % | +16.6 % |
  | drafter p alone / prior model | 0.931 / 0.931 | -1.8 % | -4.5 % | -6.0 % |
  | learned, out of fold (best of 3 variants) | 0.938-0.942 | -0.5..0.0 % | -2.7..-2.0 % | -4.2..-3.4 % |
  | learned, trained and tested on all 16 tasks (memorised, optimistic) | 0.963 | +2.4 % | +1.6 % | +0.7 % |

  (Against the A13 chain replayed at the same 4,096 round starts, 250.8 tok/s; a best-first tree of the prior's E/T
  choice without a cut: -0.2 %.) The logit lens of the layer-5 row over the 16 candidates says almost nothing
  (mean log-softmax of accepted nodes -3.00, refused -3.10, uniform -2.77): 5 of 40 layers do not know the next
  token yet. The layer-5 rows add 0.01 AUC over the drafter's own p, which is already well calibrated (0.93), and
  the 16-row prefix costs about 0.8 ms per round, which only a near-perfect cut earns back.

Not built (the gate was +5 % from the offline predictor; the best is 0.0 % out of fold, +2.4 % memorised). What
stays, all for tests and off by default: `Core::draft_lattice` and `Core::cut_taps` (test_hooks; the tap only with
NIBBLER_CUT_TAP set, otherwise no buffer and no launch), `batch_probe lattice` / `cutdata`, `draft_probe`
DRAFT_LATTICE, `tools/treecut`. `forward_tests window` (17,968 checks) and `drafted m5` pass on this build.

### Small serial kernels of the decode round (2026-12-09, branch pr-dfuse)

`docs/research/decode-round-profile.md`: nsys of a 1-request and a 4-request round kernel by kernel (exclusive time
against each kernel's bytes). There are no idle gaps between kernels (PDL hides every launch); the time above the
byte floor is kernels running below DRAM speed, the largest of them the dense_a8 quantization (77 calls, 0.70 ms of a
20.9 ms round), then the MoE start (router -> top-k -> shared gate+up, ~0.4 ms over its bytes), GDN prep + window
and attention. Three changes, all with the same bits:

- The quantization in front of the int8-row products takes a warp per (row, 256-value step) for windows (src/kern/prod
  README "Quantization of decode windows").
- The MoE start runs as one kernel (src/kern/moe README "Decode start in one launch").
- From 16 rows on, `round_z` (r / u rounded into Z16 for the products) is skipped when the next product is an 8-bit
  one with int8 rows: its quantization reads the f32 rows and rounds them to bf16 itself, the same values.

Identity (serving set, `NIBBLER_STAGE2=gdn,hc,head,attn_q,attn_k,attn_o,shared,moe_y,dense_a8,moe_a8`):
`forward_tests window` 17,968 checks, `prompt identity short` 21, `cache` 43, `parallel` 22, `drafted m5` 4 (golden
greedy prefix 439/439, the same drafts kept as before) passed; `kern_moe_tests check` and `prompta8q`, `k8_tests
a8gcheck` pass.

Speed, base (master 076688c) vs new, `batch_probe same N`, order A B B A A B B A, 15 s apart, a quiet machine (52-53
C, 2,340 MHz before every run), ms per round and tok/s:

| at once | base runs | new runs | base median | new median | gain |
| --- | --- | --- | ---: | ---: | ---: |
| 1 (512 tokens) | 20.6 20.0 20.0 19.7 ms | 19.6 19.3 19.5 19.3 ms | 20.0 ms, 158.1 tok/s | 19.4 ms, 162.8 tok/s | +3.0 % |
| 4 (256 tokens each) | 31.7 31.7 31.7 31.8 ms | 31.1 31.1 31.1 31.1 ms | 31.7 ms, 336.1 tok/s | 31.1 ms, 342.9 tok/s | +2.0 % |

The new build won every pair. Per nsys the round lost 0.8 ms at 1 at once (quantize -0.5, MoE start -0.33) and about
1 ms at 4; the A/B shows 0.6 ms at both.

Not kept: an L2 prefetch of out_proj's weights by GDN prep (bulk prefetches hold prep's CTAs until the lines arrive,
per-line prefetches queue ahead of its loads: prep lost more than out_proj gained), and the start kernel with
several CTAs per SM.

## Snapshot inside the chunk (2026-12-16, built in 09588c7; measured only together with step 1, readgap4)

A single long user message has its snapshot point (the end of the user turn) ~3 tokens before the prompt's end. Cut
there, the 3 tokens cost a 64-row K8 chunk graph of their own (~30-40 ms, est.; docs/research/basalt-0.8-pipeline.md
4.2). Now Batch (`read_piece`) cuts at every point but the last; when that one lies at most `kSnapReach` (16) before
the end and the piece runs on the chunk path, the piece reads through it (`prompt_start(..., snap)`) and the chunk
that covers it keeps the point's state aside in `stage_snap` (65.9 MB, only with a snapshot pool):
- GDN: `gdn::chunk` stores S from its registers after row snap - 1 and the three rows' hist (`Slot::snap`, `Layer::snap`);
- TAIL: `snapshot_tail` (kernels.cu) before the chunk's commit: the point's open group from rwin and the slot's TAIL;
- the rings and KV pages are positional: the slot's PLE ring (9 rows back) and DFlash ring hold the point's reach
  after 16 more rows; the read's ring commit starts at the point's reach (kRingTapRows 2,080, a 65-call ring graph).
After the read `ConvCache::snapshot_staged` saves it (`Core::snapshot_save_staged`). Same rows and arithmetic as the
cut read, so the tokens and the fingerprints stay bit-identical (`forward_tests cache`, `cache k8` cover it;
`cache k8` passed 59 checks on readgap4). No speed number of its own: it is part of readgap4's 4K +7.2 %, 32K
+5.1 %, 128K +3.8 % against 0.3.0 (docs/research/basalt-0.8-plan.md "Step-1 builds").

## cache_salt (2026-12-17)

`BatchRequest::salt` (from `RequestSpec::cache_salt`, src/server/README.md): `ConvCache::find` considers only
conversations opened with the same salt (the exact string, no hash), `open` stores it with the conversation (a
takeover keeps it). Empty = no salt = as before. `engine_salt_tests` (tests/engine, 9 checks, 12 s through gpu.ps1):
a 419-token prompt unsalted twice (0, then 401 cached), salt alpha (0: the unsalted cells are not shared), alpha
again (401), beta (0), unsalted again (401), a new prompt under two salts (0 and 0); the greedy replies are the same
tokens cold and cached. On 104K tokens (`tests/server/doc_cache_real.py`): a salted repeat of a cached request reads
all 104,635 tokens (16.5 s), the same salt again 5 tokens (17 ms), another salt all again; same reply each time.

## cache_prompt (2026-12-20)

`BatchRequest::cache` (from `RequestSpec::cache_prompt`, src/server/README.md) false: `Batch::open_read` takes the
path of a disabled cache for this request alone. The slot is reset, `ConvCache::find` and `open` are not called, so
`Running::conv` stays -2: no snapshot points are planned (their loop needs `conv >= 0`), no snapshot or staged
snapshot is taken, and `complete` has nothing to close or drop. With the host tier `start_read` skips `prepare_read`
for it (no copies back). The read is the one a fresh salt gives: the slot starts at 0 and the chunk/window choice
sees the whole prompt. Why bypass rather than open-and-drop: an open conversation would be matchable by the other
slots while it runs (`find` looks at live conversations), and `close` would take a snapshot at its end; bypassing
needs no change in `ConvCache` and keeps the snapshot pool and its page references out of it. What it still does:
when the KV pool lacks pages for its read, `make_room` evicts idle conversations as for any request (the pages have
to come from somewhere; llama.cpp's slot does the same). `engine_salt_tests` covers it (15 checks, 2026-12-20, 58 s
through gpu.ps1 with the load): the cached 419-token prompt with cache_prompt false reads all of it (cached 0) and
the unsalted repeat after it still resumes at 401; a new prompt twice with cache_prompt false (0, 0), then ordinarily
(0: nothing was kept) and again (405 of 423); the greedy replies are the same tokens either way.

## Prediction field (2026-12-20, pr-predict; OpenAI's predicted outputs, ported from the Mistral fork's lever 14)

OpenAI's `prediction` (src/server/README.md) is text the client expects the answer to repeat largely, such as the
edited file. The server tokenizes it (`RequestSpec::prediction`, bounded to the context length in `submit`), and
`GenConfig::prediction` hands it to the Generator, whose `begin` gives it to the prompt lookup as a side text right
after the prompt (`PromptLookup::set_side`). The server always runs lookup drafts, so it is always used; a runner with
`--no-lookup` ignores it.

**Where it sits.** The lookup walks the earlier places of the sequence's last token, newest first (at most
`kMaxTries` = 4,096 of them), and takes the longest match, the newest on ties. The side text's places are linked
into those chains as newer than every prompt place and older than every written token: a long agent prompt repeats
common tokens (indentation, `}`, `;`) thousands of times, so behind the prompt the side text might never be reached,
and on a tie with the prompt's copy of the file the side text, which is the edited one, wins. The side text is not
part of the sequence: the match suffix is always the real text (prompt + written), a match inside the side text
stops at its start (no junk n-grams across the prompt's end) and proposes only side tokens (none at its last token),
and `tokens()` stays prompt + written, so the conversation cache, which closes a request with `Generator::
sequence()`, keeps the real tokens. That is the difference from the Mistral fork, which pushed the prediction into
its copy index itself (and its cache took its history from elsewhere). Without a side text `find` is the same walk
as before; a side place costs one branch per candidate.

**Counts.** A lookup round whose match lay in the side text adds its kept drafts to `Generator::prediction_accepted`
-> `BatchDone` -> `Finish::prediction_accepted`, which the server reports as `accepted_prediction_tokens` (the rest of
the prediction as `rejected_prediction_tokens`). The token the model chooses at the end of a round is not counted,
even when it equals the prediction.

**Tokens.** Drafts are only checked against the tokens the model chooses (A14), so greedy requests write the same
tokens with and without the prediction, and sampled requests with sample-and-match (`NIBBLER_SPEC=match`) too. Under
the server's default for sampled requests (rs, "Speculative sampling") a different draft source can change the text
but not its distribution, as for every draft source; in the speed check below the sampled case still wrote the same
text in all four runs.

**Measured** (one session, build ppred, `tools/predbench.py` through gpu.ps1: server defaults, 32K context, 2 slots,
one request at a time, `cache_prompt` false, thinking off). The file is src/engine/policy.cpp as of master 7ba1965
(257 lines), returned with `max_drafts` renamed to `draft_cap` (11 places); the prediction is the renamed file in a
```cpp block (4,333 tokens). Each case ran A B B A (without, with, with, without); tok/s is the server's
`predicted_per_second`, the mean of the two runs with the runs in brackets.

| case | without prediction | with prediction | drafts kept (without / with) | accepted / rejected prediction tokens |
|---|---|---|---|---|
| file in the prompt with line numbers (`cat -n`), greedy | 279.1 (286.4 / 271.9) | 847.7 (856.6 / 838.7), +204 % | 3,631 of 6,549 / 4,193 of 4,201 | 4,181 / 152 |
| same, sampled (T 0.7, seed 42, rs) | 280.1 (278.8 / 281.4) | 801.8 (793.7 / 809.9), +186 % | 3,641 of 5,818 / 4,193 of 4,206 | 4,181 / 152 |
| the file in the prompt as is, greedy | 691.2 (703.7 / 678.7) | 796.0 (792.1 / 799.9), +15 % | 4,161 of 4,452 / 4,194 of 4,201 | 4,185 / 148 |
| new code, no prediction (control) | 271.4 / 278.5 | - | - | - |

With wide copy rounds (`PREDBENCH_ARGS="--copy-wide 128"`, a second server start right after, the same A B B A per
case; the option is off by default today):

| case | without prediction | with prediction | drafts kept (without / with) | accepted / rejected prediction tokens |
|---|---|---|---|---|
| file in the prompt with line numbers, greedy | 267.9 (268.0 / 267.8) | 1,496.5 (1,489.5 / 1,503.5), +459 % | 3,629 of 6,900 / 4,293 of 4,301 | 4,281 / 52 |
| same, sampled (T 0.7, seed 42, rs) | 288.9 (289.8 / 287.9) | 1,454.8 (1,445.2 / 1,464.5), +404 % | 3,640 of 6,124 / 4,293 of 4,304 | 4,281 / 52 |
| the file in the prompt as is, greedy | 1,028.0 (1,028.0 / 1,027.9) | 1,481.8 (1,479.9 / 1,483.8), +44 % | 4,249 of 5,148 / 4,294 of 4,301 | 4,285 / 48 |
| new code, no prediction (control) | 276.6 / 278.4 | - | - | - |

A copy from the prompt with line numbers never confirms (no run of 15 kept drafts), so wide rounds do not help it;
a copy from the prediction runs unbroken, so they add the most there.

All cases wrote the same 4,334 tokens with and without the prediction in all four runs, and the answer was exactly
the predicted text. With line numbers in the prompt, the prompt's copy of the file breaks at every line (each line
costs a refused window and a new match: 6,549 drafts offered for 3,631 kept); the clean prediction lets the edit run
near the speed of a plain rewrite. With the file as is in the prompt, the prompt is already a good source, and the
prediction still adds 15 %: the copy no longer breaks at the edited places, where the prompt's text differs from the
answer and the prediction's does not. The control (new code) is in the range of the defaults' new-code speeds
(AGENTS.md: 232-257 tok/s on 2026-12-10, 224-257 with the speed options); it was not run A B B A against a master
build, but without a prediction the code path differs only by one branch in `find` that is never taken.

`engine_predict_tests` (tests/engine, 12 checks, 20 s through gpu.ps1 with the load): the side text's rules on the
host (`lookup`: a tie goes to it, a longer prompt match beats it, written tokens beat it on a tie, no match across
its start, nothing proposed from its last token, `tokens()` without it, `clear` drops it); through `fp4::Engine`
(`engine`) a 772-token edit prompt with line numbers and a 518-token prediction: the same 519 tokens greedy and
sampled (T 0.7, seed 42, `NIBBLER_SPEC=match`) with and without, 486 of 500 kept drafts from the prediction (0
without), and a follow-up turn resumes at 1,290 cached tokens after the request with the prediction as after the one
without (the cache kept the real tokens). `wide`: the engine part with 128-row copy rounds (4 checks, 18 s): same
tokens, 497 of 511 kept drafts from the prediction. Engine tok/s in this test (one run each, small): 277 -> 595
greedy, 290 -> 623 sampled; with 128-row rounds 328 -> 1,270 and 343 -> 1,240.

## Snapshots along long reads (2026-12-17, `NIBBLER_SNAP_STRIDE=N`, `--snap-stride N`; the server's default 8192 since 2026-12-20)

The case (ALDRISE PR #17: a new question on a 128K document took 9.4 s instead of 0.15 s), measured on ours with
`tests/server/doc_cache_real.py` (system prompt + 104,681 tokens of repo sources + a question; serving set, thinking
off): request 1 cold 14,520 ms; request 2, a NEW conversation with the same system + document + another question:
**cached 0, read 104,675 tokens, 15,475 ms**; request 2', request 1's conversation continued: cached 104,684, 49 ms.
Why request 2 reads everything: the cache matches the token prefix (here the whole document) but resumes only from a
snapshot at or before it, and request 1 had snapshots only at the end of the first turn (taken only when that is 256
tokens or more in: this system prompt is shorter), at the last `<|im_start|>` (after the question) and at the end of
the reply. The GDN state at the document's end was never kept, so the whole read had to run again. Chat template,
thinking blocks and tokenization are not the cause (request 2's token prefix matches request 1's up to the question).

`BatchConfig::snap_stride` (Settings::snap_stride, -1: NIBBLER_SNAP_STRIDE, else 0 = off) adds two kinds of snapshot
points to a read (`Batch::start_read`):
- (5) every `step` tokens after each cut (the restart point and every other point), `step` = the stride rounded up to
  whole prompt chunks (`Core::prompt_chunk`, 8,192 by default). A read alone cuts its chunks from the start of each
  piece, so these points are chunk ends the read has anyway: the same chunks, the same rows, the same bits (with
  prompt_gdnc too). The cost is a cut: the ring commit of the piece and a snapshot save (0.8-1.0 ms, one 74 MiB pool
  entry; a conversation keeps at most 4: the first and the newest, so a long read thins its own; a conversation that
  had 3 before (root, last turn, reply end) may now hold 4, and a full pool takes older entries of idle conversations
  for it first, "Snapshot entries before conversations").
  Interleaved reads (other slots decoding) cut chunk parts at other places anyway.
- (4) the fork point: `ConvCache::Match::common`, the longest common prefix with any conversation of the same salt
  (snapshot or not), when it lies `kForkMin` (1,024) or more past the restart point. The next prompt that shares it
  (a third question about the same document) resumes exactly there. This cut is not at a chunk end: with prompt_gdnc
  the rest of the read is chunked from there, which changes rounding (as every snapshot point does with gdnc,
  "GDN scan in chunked form"); without gdnc the same bits.
Off: `common` is computed and unused, no point is added: the same reads, the same bits, the same memory.

Measured (2026-12-17, build salt, serving set incl. kv8/R16/GDNC/K4X2/A16, stride 8192 = one chunk, through
`doc_cache_real.py`; off and on back to back, the same 104,635-token document; client times include the HTTP round
trip and 48 written tokens, prompt_ms is the engine's read):

| request | off: cached / read / prompt_ms | on: cached / read / prompt_ms |
|---|---|---|
| 1 cold | 0 / 104,635 / 14,997 | 0 / 104,635 / 14,962 |
| 2 new conversation, same document, question B | 0 / 104,629 / 15,197 | 98,304 / 6,325 / 971 |
| 2' request 1 continued with B | 104,682 / 23 / 48 | 104,682 / 23 / 51 |
| 3 new conversation, question C | 0 / 104,629 / 15,290 | 104,614 / 15 / 28 |

Request 2 is 15.6x faster (it reads again from the last stride point: at most one chunk plus the question), every
further question 540x (28 ms, close to ALDRISE's 0.15 s claim and below it). On a 41K document (stride 8192) request 2
and 3 read 238 tokens each (97 ms instead of 5.8 s).

Read cost of the cuts (33,625-token cold reads with a fresh cache_salt each, 3 per run, B A A B: on 4,424 / 4,593 /
4,676, off 4,388 / 4,674 / 4,668, off 4,419 / 4,864 / 4,849, on 4,419 / 4,531 / 4,722 ms): on 4,561 ms mean, off
4,644: no cost measurable (an earlier A B B A run had off 5,657 and on 4,782 on a noisy GPU). Expected from the parts:
a ring commit and a snapshot save per 8,192 tokens, about 1 % of a chunk's 1.2 s.

Exactness (64-token greedy replies, 41K document, runs with the option off and on compared, with gdnc and without):
every cold read (request 1, requests 2 and 3 read with a salt, the salted repeats) and every cache hit that does not
touch a new point (2', the same-salt repeat) gives the same tokens on and off: the stride points do not change the
read that takes them. A resume from a stride point is a cache hit like any other: on the 104K document request 2
(6,325 tokens read on the 8-bit path, chunk-aligned) gave the same 48 tokens as its cold read; on the 41K document
(238 tokens read, under `prompt_k8_min`, so on the 4-bit path) other tokens than the 8-bit cold read, with and without
gdnc. That is the cache's existing behaviour with prompt_k8, not the option's: the same-salt repeat of request 1
(5 tokens read) differs from its cold read with the option off too. The fork point changes the read that takes it
(it cuts that read's chunks where they would not be cut): with gdnc request 3 resumed from it gave other words than
request 3 read cold (104K run); without gdnc a cut is the same bits. The existing tests with the option off:
`forward_tests cache` 43 of 43 passed (tokens and state fingerprints of cached turns equal to fresh reads).

## Model view (2026-12-14, branch pr-routes)

`GET /api/routes` (src/server/README.md "Model view") shows per written token the 8 routed experts of all 40 MoE
layers. How the engine gets them without costing tokens per second:

- GPU: `kern::MoeLayer::route` / `route_ld`. The top-k body (decode `start_kernel`'s last router CTA, or `topk_kernel`
  with dense_a8) already stores each row's 8 experts into the scratch's `idx`; beside that store it writes them as
  bytes to `route[row * 320 + layer * 8 + rank]`, a 10 KB pinned mapped buffer (`Core::routes()`, [32][40][8]). Set in
  the full windows' graphs only (decode, score; not prompt chunks, which run `moe_prompt`, nor the debug graph). No
  node, no launch, no sync, no allocation: per round rows x 8 bytes per layer more (at most 256 B per layer, 10 KB per
  round) from 8 lanes of one warp, stores nothing waits on. Always on (not gated): the cost is far below anything
  measurable, and a gate would need a graph update or a device flag read in the kernel, which costs more than the store.
  The arithmetic is untouched (the same bits; the orchestrator's identity run checks it).
- Host: after `Core::window` returns (it waits for the done word, so the buffer is complete), `Batch::decode_round`
  takes per slot the kept rows and the tokens they processed (`route_rows.h`, before `finish()`, whose next drafts
  overwrite the leaves the spans point at), and after `finish()` pushes one record per row, cut to the tokens
  delivered (the host cut of stop ids beyond kMaxStopIds). Only while the route log is watched (read in the last 2 s);
  else the round's extra host work is one `steady_clock` read. Watched: about 4 records x 64 ns per round.
- Mapping (route_rows.h, tests/engine engine_routes_tests): row j of a slot processes the token at p + j; kept rows
  0..keep-1 hold the anchor and the kept drafts (row j >= 1 ran t_{j-1}); a kept leaf (taken > 0, keep 2): its own row
  W + taken - 1 after the chain ran t_0 = the leaf; forced rounds keep every row.

## The server's defaults of 2026-12-20 (docs/LEVERS.md 39, 41, 42)

The user's decision: the measured options below are on in the server without being asked for: `prompt_r16`,
`prompt_hc2`, `prompt_gdnc`, `prompt_a16` (acts only with kv8, which stays off by default), Key16, wide copy rounds
at 128 and `snap_stride` 8192. Where: engine.cpp `core_options`, which maps `Settings` (-1 = the server's default) to
`CoreOptions`: on unless the option's environment variable is set, which then decides as before. `CoreOptions`' own
defaults stay off, so the tests that open a `Core` keep their forms; the tests that open an `Engine` from `Settings`
(`forward_tests greedy`, `think engine`, `engine_salt_tests`) now run the new defaults. Off: `--no-prompt-r16`,
`--no-prompt-hc2`, `--no-prompt-gdnc`, `--no-prompt-a16`, `--no-qsa-key16`, `--copy-wide 0`, `--snap-stride 0` (all
seven together give the old defaults; `--plan` then gives the old start's figures, 41.84 GiB in the share and 25.07
GiB pinned at 192K and 8 slots, against 42.40 / 27.66 with the new defaults; no master binary was compared).

Measured (2026-12-20, build pdef, `nibbler.exe --ctx 196608 --slots 8`, NVIDIA's checkpoint; A = the seven off flags,
B = the defaults, the same binary; each leg its own server start through tools\gpu.ps1, the app benchmark's read
prompts with a fresh prefix and its writing requests, sampled as the app sends them; other agents' GPU jobs ran
between legs, so the legs drift by up to 40 %), tok/s:

| leg | 8K / 4K (3,897) read | 32K read | 128K read | C++ rewrite | C# edit | C++ new code |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 4K 3,992 | 4,641 | 4,584 | 819 | 518 | 221 |
| B1 | 4K 3,804 | 5,813 | 6,408 | 1,278 | 595 | 211 |
| B2 | 4K 5,923 | 7,583 | 7,134 | 1,270 | 575 | 222 |
| A2 | 4K 5,640 | 5,415 | 6,150 | 813 | 513 | 225 |
| B3 | 8K 5,159 | 5,852 / 5,519 | 5,707 / 5,950 | 1,136 | 476 | 185 |
| A3 | 8K 4,043 | 5,241 / 5,959 | 4,844 / 5,568 | 825 | 511 | 211 |
| A4 | 8K 6,892 | 6,712 / 6,751 | 6,496 / 6,420 | 845 | 502 | 194 |
| B4 | 8K 7,815 | 7,778 / 7,758 | 7,521 / 7,420 | 1,284 | 599 | 214 |

- A4 / B4 ran back to back with nothing between them and repeat within 1.5 %: reads +13.4 % (8K), +15.4 % (32K),
  +15.7 % (128K); the C++ rewrite +52 %, the C# edit +19 %. Over all four pairs: 32K +23 %, 128K +21 %, rewrite +51 %,
  edit +10 %, new code -2 % (no wide round there; within the legs' spread). The 3,897-token "4K" read of the app's
  benchmark stays under `prompt_k8_min` (4,096) and on the 4-bit path, so none of the prompt options touch it.
- The gate for the combination in the prompt form (tests/gate README; `gate_run` with `NIBBLER_SCORE_FORM=prompt
  NIBBLER_PROMPT_R16=1 NIBBLER_PROMPT_HC2=1 NIBBLER_PROMPT_GDNC=1`, the serving stage set, against F, cumulative
  bounds), both PASS: the defaults (BF16 cache, so no a16): forced KLD < 2048 0.0108 (95 % 0.0133, bound 0.02), p99
  0.105, top-1 decided 0.99810, dNLL -0.0144 (-0.0110); free output dNLL -0.0033 (+0.0050), safe steps lost 0.43 %.
  With kv8 and `NIBBLER_PROMPT_A16=1` as well: forced 0.0113 (0.0145), p99 0.103, 0.99826, dNLL -0.0097 (-0.0063);
  free +0.0032 (+0.0100), 0.43 %: the same figures as `prompt_hc2`'s "on" side above.
- Tests with the new defaults (through `Settings`): `forward_tests greedy` PASS (copy/01, 439 of 439 reproduced, now
  with wide rounds: 1,563 tok/s), `forward_tests think engine` 6/6, `engine_salt_tests` 15/15, `engine_memplan_tests`
  132/132; tests/installer (`install_memory_tests` 48/48, `install_modeldir_tests` 65/65, linux `install_tests.sh`
  109/109) with new checks for the off settings. The Linux build (`build.sh`, GCC 14) compiles `nibbler`.
- The start reports: `prompt_r16`, `prompt_hc2` (level 2), `prompt_gdnc` on; `prompt_a16: off, it runs in the K8
  prompt chunks on kv8 pages only (kv8 is off)`; KV pool 15.53 GiB + Key16 copy 0.47 GiB = 766,208 tokens (789,504
  before); snapshot pool 96 x 77.2 MiB = 7.24 GiB pinned; `engine: snap_stride 8192`.

## Tests (`tests/forward`)

- `ref`, `golden`, `greedy` as in M1. `window [short|long|pair]`: every W in 1..32 and every k against the 1-row path
  (logits bits and fingerprints incl. the DFlash ring). `drafted [copy|copy2|chat|sampled|code|m5] [lookup|dflash]`:
  drafting on == off (greedy and T 0.7), golden prefixes, tokens per round by source. `prompt identity [short|long]`:
  chunked prompt of 1, 100, 2,051, 4,096, 11,738 tokens (also split at odd positions) == 32-row windows: states and
  6 following decode steps bit-identical. `prompt speed [n ..]`, `speed [reps]`: the tables above.
- M6 (`m6_tests.cpp`):
  - `cache [identity]` (41 checks): turns 2 and 3 of agent/01, agent/07 and chat/03, a fork from one system prompt
    and eviction (13 conversations in a pool of 12 snapshots), each with and without the cache. Tokens and the
    state fingerprint (GDN, TAIL, KV, PLE ring, DFlash ring) must be equal bit for bit, and the cached tokens as
    expected.
  - `cache speed`: the chat/14 TTFT above.
  - `parallel [identity]` (22 checks): 4 different chat prompts at once == each alone (tokens and states); greedy
    and sampled mixed; 2 requests arriving while 4 decode; one cancelled after 5 rounds.
  - `parallel speed [n ..] [nodraft] [code] [tokens=T] [rows=R]`, `parallel rounds [reps]`, `parallel interleave`,
    `prompt small`: the tables above.
- M8 (`think_tests.cpp`), the server's think cases on the real engine:
  - `think [batch]` (92 checks, 17 s): wrap-up at a budget of 60 (greedy, sampled T 0.7, drafting off == on),
    a 60-id forced run (long wrap-up + call opening, split over rounds), an end token inside the thinking (a turn
    sent with `thinking` set after its `</think>`), a loop of 8 equal tokens, the opening after the model's own
    `</think>`, budget + opening. Each against the contract, and the model's tokens after the engine's own ids must
    equal a reference request (prompt + the delivered ids, no ThinkControl, same sampling) read fresh and through the
    cache. Four cases at once == each alone; four 136-id forced runs at once (the batch trims the rows) == alone.
  - `think cache` (37 checks): the next turn after a reply with a wrap-up, an end-token close, a split forced run,
    a loop close: resumed from the cache == read fresh (tokens and state fingerprints), cached up to the reply's end.
  - `think engine` (6 checks): through `fp4::Engine`: `think_control()`, TokenInfo of forced ids, `predicted_n`,
    two requests at once.
- M9, the draft tree: `tree_tests [greedy|sampled|parallel]` (own executable, 55 checks, about 2 minutes for all
  three: run them one by one): with both leaves in every drafted round (`GenConfig::tree = 2`) the tokens equal
  undrafted decoding and the state after the request (fingerprint incl. the DFlash ring) equals the drafted run
  without leaves; chat/01-10 greedy, T 0.7 seeds 1, 2 and the speed test's T 1 / top-p 0.95 / top-k 20 / seed 42;
  four sampled and greedy requests at once through `Batch` == each alone. Every other test above also passes with
  `NIBBLER_TREE=2` (leaves in every drafted round of every Generator).
- Wide copy rounds: `engine_wide_tests [single|batch|profile]` (tests/engine, 44 checks, about 2 minutes for single
  and batch): wide rounds == rounds of at most 32 rows (tokens and state), see "Wide copy rounds".
- Prediction field: `engine_predict_tests [lookup] [engine] [wide]` (tests/engine, 12 checks, 20 s): the same tokens
  with and without `RequestSpec::prediction` (greedy, sampled with a fixed seed under `NIBBLER_SPEC=match`), the
  side text's lookup rules, the cache keeps the real tokens; see "Prediction field".

## Limits

- Several slots are bounded by the 32-row window: at 16 slots each gets at most 1 draft, above 16 slots the
  slots beyond 32 - 16 get none (32 slots: 1 row each). A 64-row bucket does not
  pay by the M8 measurements (see "Several slots, M8"): above 16 rows a row costs 0.9-1.0 ms at 8-16 slots, more
  than the tokens a 3rd-4th draft per slot adds; it would also need hc, moe, head, ple and accept beyond 32 rows.
- Cancellation is honoured between rounds and between prompt sub-graphs. There is no device latch for a round in
  flight (A12's mapped flag).
- The cache matches token ids only. A client that re-spells earlier text (another tokenization of the same bytes)
  gets a shorter match.
- Prompt reading is at 5,800-6,500 tok/s (2026-12-10: 6,070 / 6,232 / 5,826 at 4K / 32K / 128K), just around the
  6,500 target. The time is in the kernels (hc read_chunk, expert and tile products, GDN); the engine adds the ring
  commit (~15 ms per prompt). Prompts of 33..63 tokens run a 64-row chunk.
- hc::setup takes ~38 MB of device memory: it runs before the arena so the placement check sees only the arena.
  Prompt scratch ~1.55 GiB (8,192-row chunks, y as f16).

## Not yet

Sampling over the full vocabulary; prompt reads of several slots in one chunk; a learnt
T(slots, rows) per machine (M8 has a measured table with one learnt factor).
