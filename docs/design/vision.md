# Vision - images and video in Nibbler

How the tower's rows get into the engine and the server. The model facts are in `docs/spec/16-vision-in-the-model.md`
(cited as `S16 3.3`); this file decides what is built, why, and how it is tested. It follows the rules of
`docs/design/00-architecture.md` (cited as `A1`, `A16`, ...). Where this file and S16 disagree about the model, S16
wins.

Status: written 2026-12-11, before any code. The tower (`src/vision`) and the preprocessing (`src/media`) are built by
other tasks on this branch. This file uses only what they deliver:
- per span, a grid (t, h, w);
- the tower's rows as BF16 [rows][2048] in device memory, row-major over the merged grid (S16 4.1).

Numbers marked "est." are estimates, not measurements.

## 1. Decisions at a glance

| # | decision | why |
|---|---|---|
| V1 | Image rows enter through **virtual ids** in the prompt chunk path. A chunk row's id >= 248320 reads row (id - 248320) of a fixed device staging buffer instead of `embed_tokens`. | One branch in the one place that reads embeddings. Text rows take the same load as today, so their bits are unchanged. |
| V2 | PLE, the n-gram hash, the history and the drafter keep the **real pad id** at image cells. | The reference hashes the pad id (S16 4.3). |
| V3 | Positions: `qsa::Slot` gets a **`delta`**, and the chunk control gets a **per-row table** (own T,H,W and group-start T,H,W) that the QSA prep kernel reads when a flag says so. | Only the 10 full-attention layers use positions, and only `prep_kernel` computes rope (S16 3.6, 3.7). Delta 0 and flag off are today's bits. |
| V4 | Rows whose own cell or group-start cell lies in a media span are read **only by chunks**. Windows (decode, drafts, short prompt pieces) need only `delta`. | A window row has one position on all axes. The generation prompt puts at least 6 text cells after the last span (S16 3.5). |
| V5 | Positions are computed on the host by one **pure function** from the request's full span list (`src/engine/mrope.*`). | The closed form of S16 3.3. It is prefix-stable, so cached KV stays valid. |
| V6 | The conversation cache matches **keyed ids**: pads are replaced by values >= 2^30 derived from the media's content hash. | Without keys, two different images of the same size look the same to the cache, so the cache would reuse KV computed for a different image. |
| V7 | The server fetches, decodes and runs the tower **before** `Engine::submit`. Rows live in a refcounted device **embedding cache** keyed like V6. | The engine stays free of media code. A resent image (every agent turn resends history) does not rerun the tower. |
| V8 | The drafter is **unchanged**: it uses cell positions and commits taps of image rows like any other row. | SGLang (the checkpoint's runtime) and Basalt do the same (S16 5.2). |

## 2. Embedding injection (V1, V2)

### 2.1 Today

- The first hyper-connection read of layer 0 (`Source::kEmbed`) loads `emb + id * 2048` from `embed_tokens`
  (mapped host memory).
- It does this in `src/kern/hc/common.cuh` `source4()` and `source1()` (lines 156-176), and through them in
  `chunk.cu` `source8()` (line 52) and `prep_kernel`.
- The id comes from `Read::ids`:
  - in the window graph, `ctl_gpu->ids` (`src/engine/core.cpp:2178`);
  - in the chunk graphs, `cctl_gpu->ids` (`core.cpp:2352`). This covers the 8-bit (`g_chunk`, `g_part`) and
    4-bit (`g_chunk4`, `g_part4`) chunk graphs and the score graphs, all built by `record_chunk`.

### 2.2 Change

- **`src/kern/hc/hc.h` `struct Read`**: add `const uint16_t* emb_x`, the staging rows [kMaxChunk][2048] BF16 in
  device memory. It is null in window graphs.
- **`source4` / `source1`**: `row = id < kVocab ? emb + id*2048 : emb_x + (id - kVocab)*2048`.
  - A text row loads exactly what it loads today.
  - `kVocab` (248320) is already a constant in `hc.h` (line 21).
- **`Core::Impl`**: a device buffer `emb_x` of `kMaxChunk * 2048 * 2` bytes (8192 rows, 32 MiB), allocated at
  `open`. `record_chunk` sets `rd.emb_x = emb_x`; the window graph leaves it null.
- **`Core::Impl::job_fill_chunk`** (`core.cpp:2908-2931`):
  - chunk row j whose cell `pos0 + j` lies in a span gets `cc.ids[j] = kVocab + j`, so staging row = chunk row;
  - `hist_row[...]` and `cc.prow[j].id` keep the real pad id (`job.tokens[...]`);
  - the predecessors `p1` / `p2` must be read from `job.tokens`, no longer from `cc.ids` (today `core.cpp:2926-2927`
    read `cc.ids`);
  - the same in `job_end_chunk` (`core.cpp:2936`): `st.prev1` / `st.prev2` from `job.tokens`.
- **Staging copy**: also in `job_fill_chunk` (part 0 only), one `cudaMemcpyAsync` D2D per span piece the chunk
  covers, from `span.rows + (cell - span.cell) * 2048` to `emb_x + j * 2048`, on the engine stream before the
  chunk's graph (or its first part graph) is launched.
  - Stream order is the only synchronisation needed. Window graphs never read `emb_x`; the next chunk's copy is
    queued after this chunk's graphs.
  - Cost: 4 KiB per row. A full 8192-row chunk of image rows copies 32 MiB, about 0.13 ms (est., at about
    250 GB/s), against about 1.3 s of compute for that chunk.
- **Validation**: `Core::fill` (`core.cpp:2663, 2669`) and `job_start` (`core.cpp:2879`) already refuse ids >=
  kVocab. They stay as they are. Virtual ids are made inside the Core, never by the caller.
- **`extra_add`** (`core.cpp:2894`): skip 248056 and 248057, so pads do not take places in the drafter's extra
  vocabulary.

Why not write the rows straight into the streams after the embed read? The layer-0 read computes the norm and mix
in the same pass that writes the four stream copies (`chunk.cu:86-96`), so a later overwrite would need a second
pass. Why not a separate embedding source per row? The id already selects the row; a second array would add a load
for every row.

## 3. Positions (V3, V4, V5)

### 3.1 The position function: `src/engine/mrope.h/.cpp` (new, pure, host)

```cpp
struct MediaSpan { int32_t cell, gh, gw; };          // first pad cell, merged grid; rows = gh * gw
// For cells [c0, c0 + n): own (t, h, w) and group-start (t, h, w) of cell & ~3 (S16 3.3, 3.7).
void mrope_rows(std::span<const MediaSpan> spans, int c0, int n, int32_t (*out)[8]);
int mrope_delta(std::span<const MediaSpan> spans, int cell);   // D(cell): the shift of a text cell
int media_end(std::span<const MediaSpan> spans, int cell);     // end of the last span that starts before cell
```

- `spans` is the request's **full** span list in ascending cells, cached spans included.
- D(c) depends only on spans before c, so positions never change when a sequence grows (S16 3.5). That is why
  cached KV stays valid.

### 3.2 Kernel: `src/kern/qsa/qsa.h`, `qsa.cu`

- `qsa::Slot::pad[1]` becomes `int32_t delta`. The Slot stays 32 bytes, so the `offsetof` static_asserts hold.
- `qsa::Layer` gets `const int32_t* pos3` (device, [rows][8]) and `const int32_t* pos3_on` (device word). Both are
  null in window graphs.
- `prep_kernel` (line 198), warps 0 and 22, before `pdl_wait` (positions stay known before the wait):
  - if `pos3 && *pos3_on`: `rope_lane3(t, h, w, lane)`, which calls `rope_lane(lane % 3 == 0 ? t : lane % 3 == 1 ?
    h : w, lane)` with the row's own or group-start triple;
  - else: `rope_lane(row.pos + delta)` and `rope_lane((row.pos & ~3) + delta)`.
- Note: `(pos + delta) & ~3` would be wrong. The group starts at cell `pos & ~3`, and the delta is added after
  (S16 3.7).
- `find_row` gives `Row` the slot's delta.
- With delta 0 and the flag off, the computation is today's exactly. With t = h = w = p, `rope_lane3` is
  `rope_lane(p)` bit for bit (S16 3.8).

### 3.3 Engine: `src/engine/core.cpp`

- `ChunkControl` (line 117): `pad[0]` becomes `pos3_on`, and it gains `int32_t pos3[kMaxChunk][8]`.
  - That is 256 KiB more, copied with the rest by the chunk graph's first `copy_words` (16 blocks per 64K words,
    a few microseconds est.).
  - `record_chunk` points `Layer::pos3` / `pos3_on` into the device copy.
- `SlotState` gains `delta` and `media_end`. `reset` sets both to 0.
- `job_fill_chunk`:
  - when a span overlaps cells `[pos0 & ~3, pos0 + c)`: fill `pos3` with `mrope_rows` and set `pos3_on = 1`;
  - otherwise set `pos3_on = 0` and `qslot[0].delta = mrope_delta(spans, pos0)`. D is constant over the chunk
    then.
- At the end of a read (`job_run`, finished): `st.delta = mrope_delta(spans, st.pos)` and
  `st.media_end = media_end(spans, st.pos)`.
- `fill()`:
  - every `qsa::Slot` entry of a slot, its leaf entries included, gets `delta = st.delta`;
  - **assert** for every window row of the slot: `(pos & ~3) >= st.media_end`. A failure returns an error, never
    wrong bits.
- `Core::prompt_start(slot, tokens, error, w4, const MediaPlan* media = nullptr)` and both `Core::score(...)` take
  the plan:
  - `struct MediaPlan { std::span<const MediaSpan> spans; std::span<const uint16_t* const> rows; }` (rows: device
    pointer per span, null for spans that lie wholly before the read);
  - the Core copies the plan into `job`.
  - `Core::prompt` (the Generator's path) does not take media; tests use `score`.

### 3.4 Which path reads which rows (V4)

- **Prompt rows** (`src/engine/batch.cpp` `start_read`, lines 152-158): add to the `r.windows` choice: if any span
  ends after `(cached & ~3)` (cached = the restart point), `r.windows = false`.
  - The rule depends only on the request and its cached prefix, as the existing comment requires for prompt_k8.
  - `r.w4` stays as it is: the 4-bit chunk graphs carry the table too.
- **The last prompt token** is read by the first window. Its group start must lie at or after the last span's end.
  The template always ensures this (S16 3.5). A prompt that ends within 4 cells after a span (an assistant prefill
  that ends with an image) is refused by the Batch with an error.
- **Decode, draft trees, leaves**: windows with `delta`. Their cells are >= the prompt length, so the assert holds.

### 3.5 Text-only requests stay bit-identical

- The plan is empty, so no virtual ids appear, and every load and rope call is today's.
- `pos3_on` = 0 and `delta` = 0.
- The only new work on the text path is the 256 KiB larger chunk-control copy, and in `prep_kernel` one predicted
  branch and one more add.
- The existing identity tests (section 7, T1) and an A B B A speed run prove it.

## 4. KV, conversation cache, snapshots, resume (V6)

- **Keys**. `key(kind, hash, j) = 0x40000000 | kind << 29 | (mix64(hash + j) & 0x1FFFFFFF)`.
  - kind: 0 = image, 1 = video.
  - hash: a 64-bit hash of the original bytes plus the preprocessing result (grid t,h,w, and for video the frame
    indices and the group number).
  - Keys are >= 2^30 and real ids are < 2^18, so they never collide.
  - `unkey(k) = k & 0x20000000 ? 248057 : 248056`.
  - Both helpers live in `src/engine/mrope.h`.
- **`BatchRequest`** gets `match`, the prompt with keys at pad cells, plus `spans` and `rows`.
  - `start_read` gives `match` to `ConvCache::find` and `open`.
  - The snapshot-point search (`kEndOfTurn`, `kImStart`) keeps using the real ids.
  - `close` (`batch.cpp` about line 394) commits `match[0, P) + sequence()[P, ...)`.
- **`ConvCache`** (`src/engine/cache.cpp`) stores keyed ids in `Conv::tokens`.
  - Where it hands tokens to `Core::resume` as history (lines 81 and 110), it passes them through `unkey`. The Core
    sees only real ids.
- **Why this is safe**:
  - Snapshot points sit on text: the end of the first turn, and `<|im_start|>`.
  - A reuse that passes an image therefore needs every row key of that image equal. A different image differs at
    its first row (probability of a false match 2^-29 per row).
  - The same image in the same place gives the same keys, so a resent history reuses its KV.
- **Snapshots**: `SnapshotInfo` (`core.h:169`) gains `rope_delta` and `media_end`.
  - `snapshot_save` stores `st.delta` and `st.media_end`; `resume` restores them.
  - `prompt_start` with a plan cross-checks `mrope_delta(spans, pos) == st.delta` and fails on a mismatch.
  - A restart point 1-3 cells after an image (the first-turn point can be) is covered by V4: the read uses chunks,
    and the table gives the group start inside the image its 3-axis position.

## 5. Server flow (V7)

On the connection thread, before `submit`:

1. **Parse**.
   - `src/server/dialects.cpp` maps Anthropic `image` blocks (`source.type` base64 or url) and Responses
     `input_image` onto the OpenAI shape. Media parts already pass through (dialects.cpp lines 61-63, 162-190).
   - `chat::Encoder` emits one pad per part and `Prompt::media` (S16 2.6).
   - Remove the refusal at `src/server/generate.cpp:1243`.
2. **Fetch bytes**.
   - Allowed: `data:` URLs, base64 sources and, since 2026-12-11, http(s) URLs (the orchestrator's decision on open
     question 1: on by default, `--no-image-fetch` turns it off and refuses them as before). Local files and file ids
     stay refused.
   - The fetcher (`src/server/fetch.h`): one WinHTTP GET on the request's connection thread, synchronous. Only http
     and https; at most 20 MiB of body (a larger Content-Length fails at once, a longer chunked body when it passes
     20 MiB); about 10 s per wait and 20 s in all; redirects followed (at most 5, WinHTTP's policy refuses
     https -> http); gzip and deflate decoded; the system's proxy settings (`WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY`); the
     User-Agent `Nibbler` and nothing else about the machine; a status other than 2xx fails. Failures are a sentence
     for the client: an image part that cannot be fetched is a 400 `invalid_image` ("image 1 of the request: the URL
     could not be fetched: the server answered HTTP 404").
   - WinHTTP fires its timeouts on a coarse timer (measured 2026-12-11 with a loopback server that accepts and never
     answers: limits of 0.5, 1, 1.5 and 2 s all end the wait after 4.0 s, 6 s after 8.0 s; one connection, no
     retries). So every wait is given the phase limit or what is left of the total, whichever is less, and the total
     is checked after every read: a server that sends a byte every 300 ms is cut at the total (2.5 s limit: 2.8 s).
     With the defaults a silent server costs about 12 s, a slow one at most about 24 s.
   - The URL cache: the bodies by exact URL, LRU by bytes, 64 MiB. A failed URL's error is kept for 60 s (at most
     256 failures, the oldest dropped first) and given again without a download, so a dead link in a history does
     not cost its wait (about 12 s) on every round; after 60 s it is tried again. An agent sends its whole history every round; without the cache every picture link in it would be
     downloaded again each round, and a picture that changed in between would change the prompt and lose the
     conversation cache from there on. With it the bytes, the span keys and the prompt stay the same. One lock around
     each lookup and insert, never around a download; two requests that download one URL at once both get the body
     kept first. Video URLs take the same way (the video path takes bytes like the image path).
   - Pictures in tool results (`src/server/tool_images.h`). Some agents fetch a link with a tool of their own and
     decode the body as UTF-8: Cline's `fetch_web_content` returns `URL: ...`, `Content-Type: ...`, `Size: ... bytes`,
     an empty line, `--- Content ---` and the body, cut at 50,000 characters; a JPEG arrives as U+FFFD and control
     characters, and the model says it cannot see the picture. Before the request is encoded (after dialects.h's
     rewrite, so `tool_result` blocks of /v1/messages are role `tool` messages too; also for count_tokens and
     /apply-template, so they show the prompt the generating routes render), every role `tool` message is read for
     results whose `URL: http(s)://` line is followed by `Content-Type: image/<x>` (not `image/svg+xml`: that is text
     the model can read). The result keeps its head lines; its body becomes a one-line note ("[image/jpeg picture, not
     text: the server fetched it from the URL above and shows it after this tool result as image 1]"), and the
     picture follows the message's text as an `image_url` part with the URL, fetched now through the cache and checked
     to be a picture the tower takes (header read and plan). One that cannot be fetched keeps a note with the reason
     instead and no picture; the request goes on. The text arrives in two forms, both handled: the AI SDK's
     openai-compatible provider sends the tool's output as JSON text (`[{"query": url, "result": text}, ...]`, one
     object per link): each picture result is edited inside its JSON string and every other byte stays as sent; or
     the plain text, with one or more results (a body ends where the next `URL:` / `Content-Type:` pair begins). The
     rewrite is deterministic, so a resent history renders the same prompt.
3. **Decode and resize**: `src/media`.
   - It gives the grid (t, h, w) and the patch rows for the tower.
   - For video it also gives the frame groups and their timestamps (S16 2.3).
4. **Widen the pads**: `chat::expand_media(Prompt&, grids, timestamps, const text::Tokenizer&)`, new in `src/chat`.
   - It does S16 2.2 in token space: N pads for an image; for a video, per group, the timestamp text,
     `<|vision_start|>`, pads and `<|vision_end|>`.
   - It shifts `segments`, `turns` and later `media[].token`.
   - It returns the spans (cell, gh, gw), one per image and one per video group.
5. **Fit**: the existing context check on the widened prompt.
   - Pad ids in a prompt without media (raw completions, or text that tokenized to a pad) are refused, because the
     reference requires one row per pad (S16 4.1).
6. **Embedding cache** (new, server side): device rows per span key, LRU by bytes, default 512 MiB (128K rows),
   refcounted (`std::shared_ptr` to a block).
   - A hit skips the tower.
   - A video caches per group, because groups are independent in the tower (S16 6).
7. **Tower** on a vision worker thread with its own stream (`src/vision`), for the spans that missed.
   - The connection thread waits for it. The tower and its workspace are allocated **before** `Engine::open`, so
     the automatic KV pool is sized from what is left.
8. **Submit**: `RequestSpec` (`src/server/engine_api.h:73`) gains
   `std::span<const MediaRows> media` with `MediaRows { int32_t cell, gh, gw; uint64_t key; const uint16_t* rows;
   std::shared_ptr<const void> owner; }`.
   - `RealEngine::submit` (`src/engine/engine.cpp:173-202`) copies them like `ids`.
   - `add()` builds `match`, `spans` and `rows` of the `BatchRequest`.
9. **Lifetime**: the Batch drops the owners when the request completes (`complete()`).
   - All D2D copies were queued before, and completion follows a stream sync.
   - An evicted cache entry stays alive while a request holds it.
10. **Capabilities**: `/health` and `/props` (`src/server/server.cpp:297, 311`) report vision (and video once
    `src/media` decodes it).

### Memory budget (64 GiB share)

| item | size | source |
|---|---|---|
| tower weights, BF16 | 0.83 GiB | 333 `model.visual.*` tensors in `docs/spec/tensors-main.tsv` |
| tower workspace at the largest image (16,384 rows = 65,536 patches) | about 2 GiB est. | 65,536 x (1152 f32 + 3456 qkv BF16 + 4304 MLP BF16) and spares |
| embedding cache | 0.5 GiB (option) | 4 KiB per row |
| staging `emb_x` | 32 MiB | 8192 x 2048 x 2 |
| `ChunkControl::pos3` | 256 KiB mapped + 256 KiB device | |

Together about 3.4 GiB, taken from the KV pool, because it is allocated first. The tower's task may cap the
workspace (and with it the largest image) lower; that is its decision.

Measured (2026-12-11, installed 0.2.1): tower weights 0.83 GiB, workspace 0.27 GiB at 16,384 rows (spec 18 7.3),
embedding cache 0.5 GiB, staging 32 MiB: about 1.6 GiB. A 64 GiB share keeps its 16 GiB pool; on a 32 GiB share the
automatic pool gives way below its 4 GiB minimum, to 3.75 GiB (src/engine README).

## 6. The drafter (V8)

Nothing changes.
- `DraftCommitRow.pos` and the drafter's rope stay on cells.
- Image rows' taps are committed (`job_ring`) like text rows.
- The anchor is text.
- If acceptance after an image disappoints, the measurement to make is llama.cpp's alternative: M-RoPE text
  positions, image rows skipped (S16 5.2).

## 7. Test plan

Each GPU test runs through `tools\gpu.ps1` in about a minute or less.

- **T1 text-only identity** (existing, must pass unchanged): `tests/forward` window, prompt identity, cache,
  golden, drafted, think and tree; `gate_probe identity`; and an A B B A speed run of the user's test against
  master.
- **T2 injection identity** (GPU, new in `tests/forward`):
  - a prompt of text X (about 300 tokens) read normally, against the same ids read with a plan whose span carries
    the BF16 `embed_tokens` rows of X at cells 40..259, with test-only grid `gh = 0` ("text positions");
  - streams, logits and the next 32 greedy tokens must be equal **bit for bit**;
  - run with a small chunk size, so a span crosses chunk boundaries and chunk parts.
  - This proves virtual ids, the staging copies and the PLE ids. `gh = 0` is accepted only by `score` and
    `prompt_start` in tests; the server never makes it.
- **T3 position function** (CPU, new `tests/engine` program):
  - `mrope_rows` / `mrope_delta` / `media_end` against a fixture written by a new `tools/ref/mrope_ref.py` (a
    transcription of `get_rope_index`, S16 3.2);
  - covers images, video groups, text only, spans at cell 0, a group start inside a span, and every split point
    of a cached prefix;
  - plus the two worked examples of S16 3.4 written into the test.
- **T4 QSA rope** (GPU, `tests/qsa`): `prep_kernel` with `pos3_on` against a host evaluation of `rope_lane` per
  axis (bits); with delta 0 and the flag off, today's bits; group keys rotated at the group start's triple.
- **T5 reference fixture** (GPU test, CPU fixture):
  - `tools/ref/forward_ref.py` gains an embedding override and 3-axis positions (the scratch subclass of S16 8
    shows it is about 20 lines);
  - a `vision` fixture: about 300 cells with a 4 x 16 span and stand-in rows stored in the fixture (CPU about 1
    min);
  - a second fixture beyond 2051 cells with a span early, so the indexer selects groups whose keys were rotated
    inside the image (CPU about 6-10 min est., a one-off tool run);
  - the engine reads both in score mode with forced routing, the short one also through 8 decode windows after the
    image; first planned with the `ref` test's bounds (logits 0.2, KL 0.15 / 0.03).
  - S16 8 shows that 1D positions, a forgotten delta and wrong PLE ids each miss these bounds by 4 to 50 times.
    Greedy-text checks would miss the position bugs, so this test compares logits.
  - **Bounds as built (2026-12-11).** The first run failed one window cell (`vision` cell 292: logits 0.302 > 0.2)
    with no bug behind it. The cause is the engine's KV cells: they hold rotated K and V as BF16, and image rows
    amplify that rounding. The A1 emulation of `forward_ref.py` now does the same in the media form (text emulation
    unchanged, bit for bit), and each fixture stores that run's results as `a1_*` (`vision_fixtures.py a1`).
    Single cells after an image are chaotic: which cells come out worst depends on the realization of the rounding,
    not on its precision. So:
    - text before the first image keeps the `ref` bounds (KL 0.15 per cell, mean 0.03, top-1 at margin 0.1);
    - image rows and text after an image (to the fixture's end, windows included) are judged as aggregates against the
      A1 reference: KL mean per region <= 6 x the A1 reference's mean over the same cells; in the windows, the mean of
      logits max |d| <= sqrt(6) = 2.45 x the A1 reference's mean (KL is quadratic in logits);
    - per cell only loose bounds there: KL <= 0.4 (below cell 2051), window logits <= 0.6, top-1 at text cells where
      the margin >= 1.2 (two ids that may each move 0.6), window streams rel. L2 <= 2e-2 per layer.

    | forced routing, against the exact fixture | A1 (no K/V rounding) | A1, BF16 K/V | engine stage 1 | engine / A1 |
    |---|---|---|---|---|
    | `vision` KL mean before / image / after | 4.9e-5 / 1.1e-4 / 4.0e-5 | 2.9e-5 / 3.1e-4 / 3.0e-5 | 3.8e-5 / 9.5e-4 / 6.0e-5 | 1.33 / 3.07 / 1.97 |
    | `vision` cell 87 KL; window 292 logits | 7.3e-4; 0.049 | 6.5e-3; 0.178 | 2.7e-2; 0.302 | |
    | `vision` windows, mean logits max abs diff | 0.050 | 0.077 | 0.134 | 1.74 |
    | `vision_long` KL mean before / image / after | 6.5e-5 / 5.3e-4 / 2.2e-4 | 7.7e-5 / 2.1e-3 / 3.6e-4 | 9.0e-5 / 1.1e-3 / 2.9e-4 | 1.17 / 0.51 / 0.80 |
    | `vision_long` KL max on image rows | 2.2e-2 (cell 163) | 0.16 (cell 97) | 5.0e-2 (cell 163) | |

    How k = 6 was set: twice the largest engine / A1 ratio (3.07). The factor 2 covers the spread between equally
    precise realizations. Nearest against stochastic BF16 K/V moves the image rows' mean by 1.2x and the windows'
    logits by 1.5x (2.3x in KL). The ratio itself also swings, from 3.07 on `vision`'s image rows to 0.51 on
    `vision_long`'s. On text the engine sits at the A1 level: the text fixtures of `forward_tests ref` give KL 0.98 and
    0.49, logits 1.05 and 0.99.

    The loose per-cell bounds sit between the noise and the mistakes:
    - noise: KL 0.20 and 0.18 when the image rows move one BF16 step; 0.16 in the A1 reference itself; 0.15 with 8-bit
      K/V. Window logits 0.30 (engine), 0.39 (8-bit K/V), 0.44 (rows moved);
    - mistakes (S16 8): KL 0.76-7.9 and logits 6.4-10.7.

    What the bounds catch, emulated on the A1 reference of `vision` (BF16 K/V, forced routing, the mistake added):

    | mistake | KL mean image / after (x A1) | KL max per cell | windows: logits max, mean (x A1) | streams |
    |---|---|---|---|---|
    | h and w swapped on the image rows | 8.3e-3 (27x) / 7.6e-4 (25x) | 0.089 | 0.36, 0.205 (2.7x) | 1.7e-2 |
    | rope delta forgotten after the image | 3.1e-4 (1.0x) / 1.9e-2 (636x) | 2.58 | 0.65, 0.314 (4.1x) | 3.1e-2 |
    | `vision_long`: h and w swapped | 0.127 (60x) / 9.3e-4 (2.6x) | 5.38 | (no windows) | |

    On `vision`'s 4 x 16 grid the swapped axes are a quiet mistake: no single cell reaches even the old bounds' KL
    0.15, and only the region means see it, 4 times beyond k. On `vision_long`'s 12 x 20 grid they are loud. The engine itself with h and w swapped (a scratch build) must
    fail T5; that GPU run is pending (the GPU was taken when this was written).
- **T6 cache** (GPU, `tests/forward` cache case):
  - same text with two different images: no reuse past the image (`tokens_reused` <= the image's first cell);
  - same image resent with a second turn: reuse up to the last snapshot;
  - the continuation's logits after resume equal a fresh read;
  - a restart point 1-3 cells after an image.
- **T7 end to end** (orchestrator, server):
  - a PNG with a rendered word (PIL in the venv) sent as an OpenAI data URL and as an Anthropic base64 block;
  - the answer must contain the word;
  - a second turn resending the image must hit the embedding cache and the conversation cache (server stats).

## 8. Work pieces (disjoint files)

| # | piece | files | depends on | effort est. |
|---|---|---|---|---|
| W1 | QSA three-axis rope, `Slot::delta`, `Layer::pos3` | `src/kern/qsa/*`, `tests/qsa/*` | - | 1 day |
| W2 | hc virtual ids, `Read::emb_x` | `src/kern/hc/*`, `tests/hc/*` | - | 0.5 day |
| W3 | position function and keys | `src/engine/mrope.h/.cpp` (new), `tools/ref/mrope_ref.py` (new), `tests/engine/mrope_*` (new) | - | 0.5-1 day |
| W4 | engine core: staging, virtual ids, `pos3`, slot delta, snapshot fields, `MediaPlan` in `prompt_start` / `score`, `fill` assert, `extra_add` | `src/engine/core.h/.cpp` | W1, W2, W3 | 2-3 days |
| W5 | Batch, ConvCache, engine API: `match`, windows rule, refusal of prompts ending at a span, owners, `RequestSpec::media` | `src/engine/batch.*`, `cache.*`, `engine.cpp`, `generate.cpp` (the prompt-lookup index, line 59, skips pads), `src/server/engine_api.h` | W3, W4 | 1.5 days |
| W6 | pad widening | `src/chat/*` (new `media.h/.cpp`), `tests/chat/*` | - | 1 day |
| W7 | server: dialects, fetch, media and tower calls, embedding cache, worker thread, capabilities | `src/server/*` except `engine_api.h` | W5, W6, `src/media`, `src/vision` | 2-3 days |
| W8 | reference and identity tests: `forward_ref` media form, fixtures, T2, T5, T6 | `tools/ref/forward_ref.py`, `tests/forward/*` | W4, W5 | 1.5 days |
| W9 | end-to-end test T7 | a new `tests/server/vision_e2e.py` (or wherever the server tests live) | W7 | 0.5 day |

- W1, W2, W3, W6 and the parsing and cache parts of W7 can start at once. W7 wires `submit` after W5.
- Critical path: W1 -> W4 -> W5 -> W8, about 6-7 working days (est.). In all about 11-13 agent days.
- New test folders need entries in `components.cmake`, which belongs to the orchestrator.

## 9. Risks

1. **The real tower rows** may differ from the reference in order or scale, and every engine test would still pass.
   T7 is the guard, together with the tower task's own reference test. The order must be row-major over the merged
   grid (S16 4.1).
2. **The tower on its own stream slows the decode rounds** of other slots while it runs. Measure a 1,024-row image
   during a 4-slot decode. If it hurts, run the tower between rounds in slices.
3. **Memory**: about 3.4 GiB less for the KV pool and conversation cache (section 5; measured 1.6 GiB), whether or
   not a request ever carries an image. A server option that leaves vision off keeps today's pool.
4. **Chunks instead of windows for short rests** that touch an image: a few milliseconds slower, and only right
   after an image.
5. **The first-turn snapshot point** can lie inside the 4 cells after an image. The table path covers it; T6 tests
   it.
6. **Drafter acceptance after images** is unknown (S16 9.2).
7. **Video's nested markers** follow the checkpoint's processor; whether training used that form is not documented
   (S16 9.1).
8. **The cache key** depends on the original bytes. The same picture re-encoded by a client gets new keys, which
   costs a tower run and a cache miss, never a wrong result.
9. **Fetched URLs** (section 5 step 2): a failure is kept for 60 s, so a link in the history that times out costs
   its wait (about 12 s) once a minute at most, and a link that fails once and works later changes the prompt from
   that tool result on. A URL evicted from the 64 MiB cache is downloaded again, and a server that
   answers with other bytes then changes the prompt too. The server fetches what a client names, also on the LAN or
   this machine (no address filter): with `--host 0.0.0.0` and an API key, a client on the LAN can make it fetch an
   address only this machine reaches, though it only sees what the model says about the picture.

## 10. Open questions for the orchestrator

1. Remote image URLs (http/https): allow with an option (time limit, size limit), or data URLs and base64 only?
   The default proposed here was off. Decided 2026-12-11: fetched by default, `--no-image-fetch` turns it off
   (section 5 step 2).
2. The size of the embedding cache (proposed 512 MiB), and the largest image the tower task accepts. The reference
   allows 16,384 rows; a smaller cap changes the grid the model sees.
3. Should the tower run on its own stream next to decode, or serialised between rounds? Proposed: its own stream,
   then measure (risk 2).
4. Spec numbering: `src/vision/kernels.h` cites `docs/spec/15-vision-tower.md`, but `15-platform.md` already
   exists. The tower spec needs another number.
