# src/server - the OpenAI-compatible API server (nibbler)

Library target `fp4_server` (links `fp4_net`, `fp4_chat`, `fp4_json`, `fp4_text`, `fp4_media`, libcurl on Linux; WinHTTP, `bcrypt`, `synchronization` on Windows) and the executable `nibbler.exe` (also `fp4_nano` when src/nano is in the build). It turns HTTP
requests (OpenAI chat and text completions, Anthropic Messages, OpenAI Responses) into `RequestSpec`s for an `Engine`
and the engine's token ids back into Basalt-shaped JSON and SSE (docs/spec/14-api-compat.md). This fork serves
Mistral 5 Nano with pictures (section Images): prompts in tekken ids from src/chat's v15 encoder (docs/nano/11-chat.md), replies read by
`chat::Parser`. The engines: the Nano engine (src/nano, `nano::open_engine`) and the `FakeEngine` (`nibbler --fake`),
both behind `engine_api.h`. Tests: `tests/server` (target `server_tests`).

## Engine interface (`src/server/engine_api.h`)

As design section 14: `RequestSpec` (ids, segments, sampling, max_tokens, stop_ids, top_logprobs), `Sink`
(`progress`, `tokens`, `done`), `Finish`, `StatusSnapshot` (rows of `SlotStatus`, `n_ctx`, `total_slots`, `queued`),
`Engine` (`open`, `submit`, `cancel`, `status`). Two additions to the sketch, both needed by Basalt's responses:
`Sink::progress` (defaulted; `return_progress` chunks and llmtop's prefill line) and `Finish` as a struct with the
clocks (`prompt_ms`, `predicted_ms`, `cached_tokens`, `draft_n`, `draft_accepted`, `slot`) for `usage`/`timings`.

What an engine must do for this server:
- `submit` copies the spec and returns at once; `SlotId` is a request handle, never 0, never reused.
- Every Sink call on the launch thread; none blocks (the `Job` sink copies under a short lock and wakes the
  connection thread with `WaitOnAddress`). Order: `progress*` while the prompt is read, `tokens*`, `done` once;
  the Sink is never touched after `done` returns.
- The end token (`</s>`, id 2) is delivered as the last id, then `done(stop)`; ids listed in `stop_ids` likewise.
  `done(length)` at `max_tokens`; `done(cancelled)` after `cancel` (latched at the start of a round).
- `TokenInfo` per id when `top_logprobs >= 0` (logprob of the written token, up to 20 alternatives).
- `status()` is a copy of the last published snapshot; rows carry the request handle so `/slots` can name the
  request. It is read on connection threads for every `/slots` and `/metrics` poll.
- `Engine::open` is declared, not defined: the Qwen engine (src/engine) supplied it; nibbler.exe here opens the Nano
  engine with `nano::open_engine` instead.

Third addition (M4, compatible: a trailing member with a default and a virtual with a default):
`RequestSpec::think` (`ThinkControl`) and `virtual bool Engine::think_control() const` (false). Mistral opens its
thinking itself: an engine that returns true watches from the first `[THINK]` (34) the model writes until `[/THINK]`
(35) or `[TOOL_CALLS]`; inside it writes `wrap` after `budget` thinking tokens (the markers do not count), writes
`close` (a bare `[/THINK]`) instead of an end token (the end token is not delivered) and after `loop_tokens` equal
tokens in a row; a thinking the model opens again after its budget was spent is closed at once. `after` is `[TOOL_CALLS]`
for `tool_choice` required among several tools (written after the model's `[/THINK]`, below), else empty. The ids it writes itself
go through `Sink::tokens` like generated ones (TokenInfo with logprob 0 and no alternatives), count against
`max_tokens` and `predicted_n`, and the model then goes on from them. An engine that returns false never sees `think`
filled: the server then cancels the pass at the budget, the loop or an end token inside the thinking, drops what came
after, and submits a further pass whose prompt is the old one plus the ids kept plus its own ids (`segments` gain one
segment for them). That costs a prompt read per pass unless the engine reuses the earlier pass's cache (the FakeEngine
does, A17). The Nano engine honours it (lever 42; `NIBBLER_THINK_CONTROL=0` falls back to the server's passes).

Fifth addition (2026-12-23, GitHub issue #8): `RequestSpec::one_call`, set when the reply may hold one tool call at
most (`tool_choice` naming a function, `parallel_tool_calls: false`) and the request has tools (without them every
call goes out as text). A `[TOOL_CALLS]` in a call's arguments would open a second call, so it ends the request as a
stop id does (delivered last, `FinishReason::stop`, never fed). Where the reply stands in a call is read from the
markers as src/chat's Parser reads them (engine_api.h `CallPlace`): a `[TOOL_CALLS]` opens a call's name, the `[ARGS]`
after it the arguments, an `[ARGS]` outside a call is text; a prompt that ends with a forced call's opening starts in
the arguments, one that ends with `[TOOL_CALLS]` (the server's pass after it) in the name; a call that goes out as text
puts the reply back where it stood (`RequestSpec::text_call`, the seventh addition below). The stop needs the `[ARGS]`:
a call written `name{...}` without it (the parser's fallback) leaves the engine writing until the server's cancel.
The server cuts the reply at the first call's end either way; the engine-side stop keeps the second call's tokens,
which the engine would write until it saw the cancel, out of the conversation cache, so the client's next turn
continues the cached conversation instead of re-reading the prompt's last chunk. The server follows the same reading
(generate.cpp) and decides what that `[TOOL_CALLS]` means; it never reaches the parser as a call of its own:
- While a call the client gets is open (`Parser::call_open`: its arguments no complete JSON value yet, or one with a
  string in it, whose end only the next token confirms; a bare value, broken JSON, `name{...}` without `[ARGS]`), the
  call ends there, its arguments as written or mended where only backslashes are misplaced (`src/chat/README.md`); after
  any other complete one the reply has already ended.
- After calls that went out as text (`--unknown-calls-as-text`, a name no client could offer), it opens the first call
  the client gets, and the engine writes on through it (lever 70; until then the engine stopped there and one more pass
  went on from it). It is held until the next id comes.
- With no token left after it (the cap), the reply ends before it (`length`); the held id counts as written, so
  `completion_tokens` and `predicted_n` show `max_tokens`.

The Nano engine and the FakeEngine honour it; engines may ignore it (the server's cut and cancel then do the work;
the FakeEngine's `ignore_one_call` tests that path).

Sixth addition (2026-12-23): `RequestSpec::think_calls`, false under `tool_choice` required or named and without
tools: the call comes after the thinking, so a `[TOOL_CALLS]` inside `[THINK]` ... `[/THINK]` is thinking text, as the
Parser reads it (`chat::Parser::reset`). `CallPlace` follows the thinking for it (`thinking`), and the engine's
ThinkControl leaves the thinking only at `[/THINK]` (its budget and `after` still apply); with it true (auto with
tools) a `[TOOL_CALLS]` there ends the thinking and opens a call, as the model writes it.

Seventh addition (lever 70, 2026-12-24): `RequestSpec::text_call`, the parser's verdict on a call, asked with the ids
of its name when its `[ARGS]` comes (`chat::call_is_text` with the request's tools and rules). A call to a name no
client offered goes out as text and the parser is back where it stood, the answer or the thinking; `CallPlace` alone
stayed in that call's arguments, so one_call's stop took the next `[TOOL_CALLS]` for a second call (the first call
the client gets: a pass of the server's after it; a `[TOOL_CALLS]` in a later thinking under `required`, thinking
text there: a pass each until the cap), and ThinkControl had left a thinking the text call came from (its budget,
loop limit and `after` off). engine_api.h `CallTrack` / `call_step` keep the name's ids until the `[ARGS]` decides and
step back on a text call; the Nano engine (one_call and ThinkControl) and the FakeEngine use it. An engine that
honours one_call must honour it too: the server no longer goes on after the engine's stop.

Fourth addition (vision, design section 4; the Qwen form, this server never fills it): `RequestSpec::media`, one `MediaRows` per image or video frame group:
`cell` (the prompt index of its first pad), the merged grid `gh` x `gw`, `key` (the span's content key, below),
`rows` (device BF16 [gh*gw][2048], row-major over the merged grid) and `owner` (a `shared_ptr` that keeps the rows
alive; the engine holds it until the request is done). Spans ascend, do not overlap, cover every pad id of the
prompt, and the prompt ends at least 4 tokens after the last one; the server checks this before `submit`, and the
FakeEngine checks it again.

## Routes

| Route | What |
|---|---|
| `GET /`, `/dashboard` | The dashboard page (below), text/html; no API key needed. |
| `GET /health`, `/api/health` | `{"status": "ok", "max_context", "model", "images": false, "image_fetch": false}`, and with the Nano engine `"memory": {"device", "pinned"}` (bytes the server holds by its own count, `gpu::held`: the engine's arena and its pinned mapped memory; a Qwen server's `--plan` beside it on Linux counts them as free); no API key needed. |
| `GET /props`, `/v1/models`, `/models`, `/v1/models/<id>` | Model id `mistral-5-nano` (`--alias`), n_ctx, slots, `build_info`, `chat_template` "mistral tekken v15 encoder (src/chat)", `eos_ids` `[2]`. `/props`: `default_generation_settings.params` Mistral's recommended sampling (below), `modalities: {"vision": false, "video": false}`; `/v1/models`: `architecture.input_modalities` `["text"]`. Same shape as the Qwen server's. |
| `GET /slots` | Basalt's field names, one row per slot, from the snapshot. |
| `GET /v1/status` | The part of Basalt's object that tools read to wait for an idle server (the key rule of `/slots`): `{"engine": "nibbler <version>", "model", "checkpoint", "concurrency": {"running", "queued", "serving"}, "activity": {"requests", "in_flight"}, "context": {"native", "max_positions"}, "dialects": ["/v1/chat/completions", "/v1/messages", "/v1/responses"]}`. `model` is the model id (`--alias`), `checkpoint` the name of the checkpoint's folder behind it (the last component only, never the path; null with the fake engine). `running`: requests in a slot; `queued`: every other request being handled (still being prepared before the engine: checks, encoding, a picture fetched or run through the encoder; in the engine's queue; between two passes; or finished by the engine with its end not yet processed by the connection thread); `serving`: the slots; `requests`: every request the engine took, so it only grows (once they have ended, `/metrics` `totals.requests`); `in_flight`: running + queued, as Basalt's. The server counts them itself (api.h `preparing`, `taken`, `ended`: a request is taken when its first pass is submitted, ended before the answer's end goes out, or after an exception), so a client holding its answer never finds it running, which the engine's snapshot, a round behind, could still show; the snapshot only splits the count into running and queued. A request refused before the engine is queued while it is checked, never in `requests`. `/status` is not served: Basalt's is another object (its page's status). |
| `GET /metrics` | Basalt's JSON: the 12 newest finished requests and the totals (llmtop reads it because `build_info` starts with "basalt"); a request's `decode_tok_s` is the tokens after the first over the time since it (as `/slots` `tok_s`), null for an answer of one token or none; `engine.cache` the conversation cache's counters (below); `engine.vision` the image path's counters (vision.h `stats_json`: pictures seen, encoder calls and ms, the embedding cache). |
| `GET /api/monitor`, `?id=`; `POST /api/monitor/clear` | Last 100 requests; detail with input (indented as Basalt, so llmtop splits the messages), reasoning, answer, tool calls, usage, as they stream. |
| `GET /api/agents?window=S` | The monitor's requests as agents (agents.h, for the dashboard page), conversations active in the last S seconds (default 10800): `{"now", "agents": [{key, title, state, kind, requests, tools, ctx_tokens, slot, started_at, last_at, active}]}`, working ones first. 400 for a window that is not a number >= 0. |
| `GET /api/agents/detail?key=K` | One agent's task, latest instruction, error, and its latest request's thinking, answer and tool calls (main argument), unwrapped: `{"key", "lines": [{"kind": "text\|thinking\|answer\|call\|info", "s"}]}`; `info` lines head the sections. 404 for an unknown key, 400 without one. |
| `GET /api/routes?since=N` | The model view (below): the routed experts of the tokens the engine ran after record N, `{"layers": 28, "experts": 512, "next", "dropped", "tokens": [{"seq", "request", "slot", "id", "text", "experts": [280 ints]}]}`. since 0 or absent: the newest 64. At most 512 tokens per answer. 400 for a since that is not a number. |
| `POST /v1/chat/completions` | Plain and streamed; `image_url` parts (data: URLs, base64, http(s) URLs), `video_url` refused (400); reasoning_effort (low / high / max, below), tools/tool_choice (forced call)/parallel_tool_calls (below), stop strings, logprobs/top_logprobs, return_progress, stream_options.include_usage, seed, sampling ranges as Basalt; keep-alive comments while the prompt is read. |
| `POST /v1/completions` | Raw prompt (control-token names such as `[INST]` parsed), plain and streamed; `<s>` is put in front unless the text starts with it. `logprobs: true` / `top_logprobs` (master's lever 46) in the chat form, `"logprobs": {"content": [...]}` in the choice and the stream chunks (not OpenAI's legacy `logprobs: <n>` form, which stays a 400). |
| `POST /v1/messages` (also `/v1/v1/...`) | Anthropic Messages as Basalt 0.7.1 (dialects.cpp rewrites it as a chat request, writers.cpp answers): system blocks, text/image (base64 source)/thinking/tool_use/tool_result blocks, tools with `input_schema`, `tool_choice` auto/any/tool/none (and its `disable_parallel_tool_use`), `thinking` disabled/enabled with `budget_tokens`, `output_config.effort`, `stop_sequences` (no limit; `stop_reason` `stop_sequence` with the string), typed SSE events (`message_start`, `content_block_*`, `message_delta` with usage and timings, `message_stop`, `error`). Unknown model 404 `not_found_error`. |
| `POST /v1/messages/count_tokens` | `{"input_tokens": N}`: the prompt the same request would get (tool order included), without the engine. |
| `POST /v1/responses` | OpenAI Responses, stateless (`previous_response_id`, `conversation`, `background`, `prompt` 400): input items (message with `input_text` / `input_image` (data: URL), reasoning with `reasoning_text` or our `encrypted_content`, function_call, custom_tool_call, function_call_output; namespaces flattened), function/custom/namespace tools (hosted ones dropped), `tool_choice`, `parallel_tool_calls`, `reasoning.effort`, `max_output_tokens`, `include: ["reasoning.encrypted_content"]`; events with `sequence_number`, `response.in_progress` as keep-alive; `incomplete` at the cap. `GET`/`POST /v1/responses/<id>...` 404 `not_found`. |
| `POST /apply-template`, `/tokenize`, `/detokenize` | As llama.cpp/Basalt (`/apply-template` with the stable tool order). |
| other known families (`/v1/embeddings`, `/v1/audio`, ...) | 501 with a JSON error. Unknown paths 404, wrong method 405 with `Allow`. |

Beyond the route table (S14 2.2, 2.8):
- **Stable tool order** (tool_order.cpp, Basalt's): the last 64 tool name orders are remembered; a request whose
  tools share at least half their names with a remembered order (the one sharing most, ties to the newest) gets
  the known names in that order, then the new ones as sent, so a client that shuffles its tools keeps its cached
  prompt. Fewer than 2 tools or a repeated name: as sent. Used by all three chat families, count_tokens and
  /apply-template.
- **Reasoning effort**: every chat prompt carries `[MODEL_SETTINGS]{"reasoning_effort": E}`: none / minimal / low ->
  `low`, medium / high -> `high` (also the default), xhigh / max -> `max` (src/chat, docs/nano/11-chat.md 3.2). There
  is no "off": whether the model thinks at `low` is up to the model. Anthropic `thinking: {"type": "enabled"}` asks
  for `high` whatever its `budget_tokens` (which still caps the thinking, below); `output_config.effort` wins.
- **Sampling defaults**: Mistral's recommendation for the fields a request leaves out: temperature 1.0, top_p 1.0,
  min_p 0.005, top_k off (0) (`kDefaultSampling` in api.h; /props shows the same).
- **Answer room and the thinking's ends**: the model opens its thinking with `[THINK]`. A chat request with a cap of
  32 or more keeps `min(max(512, cap/4), cap/2)` tokens for the answer (`--answer-room N` sets it, 0 off); the budget
  counts the tokens between `[THINK]` and `[/THINK]`, and at `cap - reserve - 1 - W` of them the server (or the engine,
  ThinkControl) writes Basalt's wrap-up "\n\nI have thought about this long enough; time to give my answer.[/THINK]"
  (W tokens; a bare `[/THINK]` when the cap has no room for it). `reasoning_budget_tokens`, `thinking_budget_tokens`,
  `reasoning_budget` or `thinking.budget_tokens` set a smaller budget; a value <= 0 opts out. An end token inside the
  thinking becomes `[/THINK]` and the model answers; 256 equal tokens in a row (`--thinking-loop N`) close it too. A
  named forced call (`tool_choice` named, or required with one tool) puts its opening `[TOOL_CALLS]name[ARGS]` at the
  end of the prompt, so the model writes the arguments without thinking first. Required among several tools: the model
  may think, and its answer must open with `[TOOL_CALLS]` (ThinkControl `after`, or the server writes it in place of the
  answer's first id with one more pass). A `[TOOL_CALLS]` alone at the end of the prompt made the model write its
  thinking as the tool's name: it opens nearly every reply with `[THINK]`, also at effort low
  (tools/nano/toolgate_nano.py, 2026-12-21: 4 of 117 greedy and 8 of 234 sampled required calls). A call to a name the
  request's tools do not have is a call like the others, so an agent can answer "unknown tool" and the model correct
  itself (issue #8: as text it ended the agent's task with the control token in front of its user). It goes out as the
  text the model wrote (`[TOOL_CALLS]name[ARGS]...`, with the white space around it, in the answer or the thinking where
  it stood) when the request has no tools (or `tool_choice` none), when the name is no tool name (letters, digits, `_`,
  `-`, `.`; the model's thinking written after a `[TOOL_CALLS]` is not one), or with `--unknown-calls-as-text` (0.4.12's
  behaviour); the Parser decides it (`chat::Unknown`), and calls after such text keep their client indexes 0, 1, ...
  Under `tool_choice` required or named, and without tools, a `[TOOL_CALLS]` in the thinking is thinking
  (`RequestSpec::think_calls`): the thinking goes on, its budget counts it, and the call must still come after it. A
  Messages answer without streaming gives a call whose arguments are no JSON object (`42`, JSON that is broken and not
  mended by the parser, `src/chat/README.md`) as a text block with the model's text (a `tool_use` input must be an
  object), and says `stop_reason` `tool_use` only when a `tool_use` block remains (else `end_turn`). How many calls:
  `tool_choice` required means at least one, the model may write more (vLLM's grammar for it allows a list); a named
  choice gets one, and the reply ends after it (`tool_calls`), as Basalt;
  `parallel_tool_calls: false` (chat and Responses; Anthropic's `tool_choice.disable_parallel_tool_use`, which the
  Messages dialect turns into it) ends the reply when the first call's arguments are complete, and the engine stops at
  the second call's `[TOOL_CALLS]` (`RequestSpec::one_call`, above; calls that went out as text do not count). Each must
  be a boolean or null, else 400. Call ids are 9 letters and digits, Mistral's form.
- **Host and Origin** (no API key only): `Host` must be an IP, `localhost`, `*.localhost`, one of the server's names
  (listen address, PC name and `.local`, `host.docker.internal` when bound beyond loopback) or `--allowed-host`
  (`"*"`, `.example.org`), else 403 `forbidden` (also /health). A POST under `/v1/`, `/tokenize` or `/detokenize` with
  an `Origin` must come from `--trusted-origin`, an app scheme, the same host:port as `Host`, or a loopback/own name
  (never an IP), else 403; and must be `application/json`, else 415.
- **Per-token timings**: `"timings_per_token": true` puts the running `timings` in every streamed chat chunk; the
  monitor record's `timings` is updated with every batch while the request runs (the engine's figures at the end).
- `response_format` (`json_object`, `json_schema`) is accepted: the encoder writes the schema into
  `[MODEL_SETTINGS]` as `"json_schema"` (json_object as object-or-array), as Mistral's format has it; nothing
  constrains the sampling. The Responses `text.format` becomes chat's `response_format`; other types 400.
- **`cache_salt`** (2026-12-17, vLLM's name; servers from 2026-12-17): an optional string in a chat, completions,
  Messages or Responses body. The conversation cache shares prompt cells only between requests with the same salt:
  a request with a salt never resumes from an unsalted conversation or one with another salt, and an unsalted request
  never resumes from a salted one. Absent, `null` or `""`: no salt, exactly as before (unsalted requests share with
  each other). Not a string: 400. Uses: honest cold-read benchmarks (a fresh random salt per request reads the whole
  prompt, whatever ran before; `usage.prompt_tokens_details.cached_tokens` is then 0) and keeping users apart (each
  user's id as the salt). How: `RequestSpec::cache_salt` -> `BatchRequest::salt` -> `ConvCache::find` matches only
  conversations opened with the same salt (the exact string is compared, no hash, so no collisions); a salted and an
  unsalted read of the same prompt give the same tokens (`engine_salt_tests`). Every pass of a request (the thinking's
  second pass) keeps the salt. Cost: one string compare per cached conversation per lookup.
- **`cache_prompt`** (2026-12-20, llama.cpp's field; merged from the Qwen server 0.4.7): missing, `null` or `true`
  changes nothing. `false` reads the whole prompt cold and leaves nothing behind: `RequestSpec::cache_prompt` ->
  the Nano engine's `Job::cache`: no match against the slot's cached tokens (`pick_for`), no snapshots while it reads,
  and when it ends its slot keeps no conversation (its snapshots dropped). The Nano engine keeps one conversation per
  slot, so the slot such a request takes (an empty one first, else the least recently used) loses the conversation it
  held, as for any request that does not continue it. Not a boolean: 400. Accepted in the Messages and Responses
  bodies too; every pass of a request keeps it. Tests: server_tests `nocache` (FakeEngine). Benchmarks that send it
  (the App's speed test, tools/appbench.py, prosebench.py) read every prompt cold, also the parallel streams'
  identical prompts.
- **`prediction`** (2026-12-20, OpenAI's predicted outputs; pr-nano-l14, and master's lever 9 for Qwen's lookup drafts: one field, one path): `{"type": "content", "content": "<text>"}`,
  or `content` as a list of `{"type": "text", "text": ...}` parts, which are joined. This is the text the answer is
  expected to repeat largely, such as an edited file. It is read in chat completions and in /v1/completions (Messages
  and Responses have no such field: their bodies' `prediction` is ignored). The server tokenizes it as plain text (control-token names stay text) and hands it
  over as `RequestSpec::prediction` on every pass of the request. The Nano engine with `--copy` copies drafts from it as
  from the prompt (src/nano/README.md "Prediction field as a copy source"). Drafts are only checked against the
  tokens the model chooses, so the answer is the same with or without it; only the speed changes. Without `--copy` it
  is ignored. It is a hint, so a shape the server does not know is ignored instead of refused: not an object, a `type`
  other than `content`, `content` neither a string nor a list, parts that are not text parts, or an empty text. With a
  prediction, `usage` gets `completion_tokens_details` with `accepted_prediction_tokens` (drafts copied from the
  prediction and kept, `Finish::prediction_accepted`, at most the prediction's length) and
  `rejected_prediction_tokens` (the prediction's other tokens); the streamed usage chunk too. Without one, `usage` is unchanged. Tests:
  server_tests `prediction` (FakeEngine); Qwen's engine: `engine_predict_tests`.

Refusals as Basalt: JSON errors with line/column, unknown model 404 `model_not_found`, prompt + max_tokens + 8 over
the context 400 `context_length_exceeded`, `logit_bias` 400, a malformed `response_format` 400; pictures and video
400 (next section). All refusals happen before `submit`.

## Images (video refused)

Pictures in user messages and tool results, in all three families (chat `image_url`, Anthropic `image` with a base64
or url source, Responses `input_image`), as the Qwen server took them (vision.h): bytes from data: URLs, base64 and
http(s) URLs (`--no-image-fetch` refuses URLs; without `--image-fetch-private` only from public addresses, every
redirect hop too: fetch_guard.h says how each system checks), decoded by src/media, the encoder's rows from the embedding cache
(`--image-cache-mib`, 256; 6 KiB a row) or from the encoder. The encoder is Mistral 5's own (src/vision/pixtral.h:
the Pixtral encoder of params.json's vision_encoder, its 2 x 2 patch merger and the adapter into the LM's 3072),
loaded before the engine; `--no-vision` leaves it out.

- Memory: the 3.1 GiB of weights and the embedding cache sit in pinned host memory (the same LPDDR5X on this chip),
  out of the GPU share the engine fits its context to; each layer is copied into one of two GPU buffers on a stream
  of its own while the layer before it runs, so the products read GPU memory as before. On the GPU: the workspace
  (0.63 GiB for the largest picture) and the two buffers (0.2 GiB). Windows, 64 GiB share, 8 slots, the App's
  options: 114,688 tokens of context a slot with pictures, 135,168 with `--no-vision` (45,056 with the weights in the
  share). A picture of 2,035 rows encodes in 1.14 s either way; a small one (88 rows) in 97 ms against 66 ms, the
  layer copies being the longer part.

- Preprocessing (media.h, section Pixtral): mistral_common's ImageEncoder: the longer side scaled down to
  `--image-size` (1540, the most), resized (cv2's bicubic) to whole cells of 28 pixels, CLIP mean and std; the
  encoder's workspace is sized for the largest grid of that size (`pixtral_max_patch_rows`: whole cells, so 1024
  gives 74 x 74 patches). Checked
  against mistral_common itself (tools/vision/pixtral_ref.py): the same grids and patches to 3e-6.
- Prompt (src/chat): one `[IMG]` per picture where it stands (a user turn or a tool result of text and then one
  picture puts the picture first, as mistral-common orders both; pictures in assistant or system messages are refused); the server
  widens it to gw `[IMG]` and an `[IMG_BREAK]` per row of cells, `[IMG_END]` after the last row (chat/media.h).
- Engine: `MediaRows` per picture (cell of its first `[IMG]`, gh x gw rows); the Nano engine replaces the `[IMG]`
  embeddings with the rows (k::media_rows after the embedding) and holds each row as an id at or above the vocabulary,
  derived from the picture's key, so the conversation cache tells pictures apart and resumes past them.
- Video, file ids and the Anthropic `file` source are refused (400) before the engine. The monitor shortens long
  data: URLs and base64 data in a request's input (`elide_media`, monitor.h).

## Agents (`agents.h`)

`list_agents(monitor, now, window, max_rows)` and `agent_details(monitor, key, width)`: the Video repo's llmtop.ps1 monitor code
in C++, with the same rules. A conversation is the requests with the same system prompt and first user message
(key: a hash of both, the record id without a user message); one whose first user message starts with a summary
("Context summary:", "<summary>", ...) continues the latest conversation with the same system prompt; a request
without tools whose system prompt or task mentions "summar" or "title" joins the conversation nearest in time (kind
`title`/`summary` only when alone) but never gives it its title or task: a conversation without a task of its own is
`request <id>`. An input the monitor cut (131,072 characters) is scanned message by message, and the message the cut
fell in is closed and read too, so a very long first user message keeps its start: the request keeps its task, title
and conversation. Kind `subagent`: a system prompt with "file search specialist" (OpenCode's
explore) or a task that starts "You are a subagent". The title is llmtop's Task-Title (the summary's goal, tags and
markdown taken off). States: `waiting` (queued), `reading` (no output yet), `thinking`, `writing`, `calling` (a call
being written), `tool` (ended with tool calls, no next request yet; `done` after 15 minutes), `done`, `error` (the
request ended in an error; the details show it). The state, slot and `ctx_tokens` are those of the latest running
request, else the latest; a conversation's own requests go before its title/summary helpers. Where the server knows more than
llmtop: the record carries the slot (looked up in the engine's snapshot once per pass), the prompt's tokens (at
submit) and the tokens written so far, so `ctx_tokens` is exact (an estimate of 4 characters per token only for a
request refused before submit). Cost: what a request's input says is read once and kept in the record
(`agent_facts`); a call copies the list under the list lock and a few numbers of each record under its own mutex
(100 records with 40 KB each: 0.43 ms for the first call, then 0.04 ms).
Details wrap by code points to `width` columns (wide characters 2), at spaces where possible; `width` <= 0 keeps the
lines as they are; controls and bidi overrides become `?`, tabs 4 spaces. Thinking and answer: their last 32,000
characters.

## Threads

One thread per connection (fp4_net), and one vision tower thread (when images are served) that runs every tower
call in turn. The connection thread encodes the prompt (and waits for the tower on a cache miss), submits, then waits on its `Job`,
turns ids into parser events and writes chunks; it polls `cancelled()` and calls `Engine::cancel` when the client
goes. Status routes never wait for the engine. The monitor records are filled by the connection threads.

## What the server costs (measured 2026-12-08, real engine, build srv)

The speed test's tok/s is the final chunk's `timings.predicted_per_second`: the engine's own `decoded_n /
predicted_ms`, where `predicted_ms` runs from the end of the prompt read to the end of the last round.
`predicted_per_second` (and `predicted_per_token_ms`) is 0 for a one-token answer, which has no such interval; while
a request runs (`timings_per_token`, the monitor) it counts the tokens after the first batch over the time since it,
0 until a later batch. A client
that times the streamed events itself (`tests/server/stream_speed.py`, the speed test's request) sees the same
within 0.3 %: C++ new code 131.6 tok/s engine / 131.7 client, C++ think-then-code 98.1 / 98.1, C# 91.5 / 91.5,
JS 97.8 / 97.8. The same prompt ids and sampling (T 1, top-p 0.95, top-k 20, seed 42) through `nibbler-run` (the
Generator alone, 1 slot, 32K context) give the same tokens at 131.25 and 97.7 tok/s, so the server adds nothing
measurable per round (the launch thread's host time besides the spin wait: src/engine/README.md, `NIBBLER_TRACE`).
Outside the engine's clocks a request spends about 1 ms in the server (parse, template, submit; done to the last
write). The user's speed-test runner (dot-sourced, headless) gave C++ new code 131.9, 1 at once 137.1, 8 at once
440.3 tok/s in the same session; the lower numbers of an earlier run came from that run's conditions, not the
server. A thinking request that reaches its budget without `think_control()` costs a cancelled round and a re-read
of the kept thinking (the conversation cache has no snapshot at the cut). Measured 2026-12-08 (build tc,
`think_real.py measure off|on 3 300`, twice each, alternating): "think, then C++" with `thinking_budget_tokens` 300,
`max_tokens` 700, seed 42, three different prompts. Off (`NIBBLER_THINK_CONTROL=0`, the server's second pass): 2
engine passes, 5-13 tokens and 1 whole round after the budget dropped, 320 prompt tokens read again (~110 ms of
prompt read). On (the engine's forced rows, M8): 1 pass, nothing dropped, nothing read again. The replies are
identical in both modes, character for character; time to the last byte 7,758 / 7,254 / 6,438 ms off against
7,536 / 7,037 / 6,174 ms on (second round 7,681 / 7,265 / 6,404 against 7,582 / 7,047 / 6,182): 99-264 ms, median
220 ms (3 %) less per request that reaches its budget.

`stream_speed.py nibbler.exe [--port P] [new|think|par:N ...]` starts nibbler, runs the cases and stops it; GPU, so
through tools\gpu.ps1 (`-Is`, because gpu.ps1 takes a bare `-I` for one of its own parameters):
`pwsh -File tools\gpu.ps1 -TimeoutSec 90 <basalt>\.venv\Scripts\python.exe -Is tests\server\stream_speed.py build\<name>\bin\nibbler.exe`.

## nibbler

`nibbler [--fake] [--host 127.0.0.1] [--port 8086] [--alias id] [--models dir] [--model-dir dir] [--api-key k]
[--ctx n] [--slots n] [--kv-gib g] [--prompt-chunk n] [--trunk8] [--head8] [--build-info text] [--answer-room n]
[--thinking-loop n] [--allowed-host name] [--trusted-origin url] [--fake-speed tok/s] [--fake-read tok/s]
[--fake-round n] [--fake-reply n] [--fake-think-control] [--unknown-calls-as-text]`. Without `--fake` it opens the Nano engine
(`nano::open_engine` with `nano::EngineOptions`; a build without src/nano refuses and says so). Defaults: `--ctx 131072`
(2 .. 2,097,152 tokens: a value outside, or one that is not a whole number, stops the start with exit code 2 rather
than being clamped; the Nano engine fits it to the free GPU memory), `--slots 4` (1..32), the fake engine the same. `--trunk8` and `--head8` (default off) are the Nano engine's 8-bit block linears and output head.
`--kv-gib` is accepted for the Nibbler App and unused. (`--mtp N` follows once the engine has it.) The Qwen engine's
options (`--kv8`, `--prompt-r16`, `--prompt-gdnc`, `--prompt-k4x2`, `--no-prompt-k4x2`, `--prompt-a16`,
`--prompt-k8-min`, `--copy-wide`, `--snap-stride`, `--host-cache-gib`, `--qsa-key16`, `--image-max-pixels`,
`--image-cache-mib`, `--late-system-as-user`) stop the start with exit code 2 and a sentence; `--w4-file`,
`--drafter-dir` are accepted and ignored with a note (the Nibbler App passes some of them). `--no-vision`,
`--no-image-fetch` and `--image-fetch-private` act as described under Images.

`--no-k8-tma` and `--k8-tma` (2026-12-23): accepted and ignored with one line, `nibbler: --no-k8-tma ignored: the 8-bit
prompt products always run on the TMA-fed tiles (the off switch is gone)`. The installed App 0.3.11 still sends
`--no-k8-tma` when its switch is off; the switch is gone from `--help`, the engine's options and `NIBBLER_K8_TMA`
(src/nano README "W8A8 group tiles on TMA").

`--ctx-strict` (2026-12-23, GitHub issue 8): when the `--ctx` asked for does not fit, the Nano engine refuses to
start (exit code 1, `nibbler: the engine did not start: context N does not fit the free GPU memory (...): the largest
that fits is M; ...`, or `not even 8192 fits`, then what to do: on Windows the GPU share that would hold it) instead
of starting with M and saying so; for clients set up for a fixed length. The free memory it fits into is MemAvailable
less the pinned host memory and 4 GiB more on unified memory (the DGX Spark), as before elsewhere (src/nano README
"Context").

`--kv-disk-dir DIR`, `--kv-disk-gib G` (2026-12-25, src/nano LEVERS 65, default off): a clean stop writes the cached
conversations to DIR (at most G GiB, default 8, the most recently used first), and after a restart a request that
continues one reads it back into a slot instead of reading the whole prompt; the same tokens (src/nano README
"Conversations kept across a restart"). It stores what users wrote, so it is never on unasked; the server makes DIR
readable by the current user alone (Windows: a protected DACL with that user only, on the folder when it makes it and
on every file; Linux: mode 0700 and 0600). A clean stop is Ctrl+C, SIGTERM (Linux), or on Windows the named event
`Local\nibbler-stop-<pid>`, which any program of the same logon session can set (there from the moment the server
listens); killing the process or closing its console window writes nothing. `start-nano.ps1 -KvDiskDir DIR
[-KvDiskGib G]`.

Model files: the checkpoint folder holds `tekken.json` (the tokenizer) and, for the real engine, `params.json` and the
weights. `--models DIR` or `--model-dir DIR`: DIR is the checkpoint, or holds it as `mistral-5-nano\` or
`Mistral-5-Nano-95B-A7B-Preview\`. Without them: `NIBBLER_MODEL_DIR`, else `<exe dir>\..\models` (same two names),
else this machine's development folder `D:\Models\Mistral-5-Nano-95B-A7B-Preview` (not with `NIBBLER_RELEASE`). A
missing file stops the start with exit code 1 and a plain message naming the file and the folder. The engine's own
start errors are printed as it gives them. `tests/server/installed_layout.py` still checks the Qwen layout and is not
ported.

Master's later Qwen options (merged 2026-12-19 with server 0.4.5): `--prompt-hc2` and `--tables-gpu` are accepted and
ignored with the note like the other Qwen options; `--snapshots auto` keeps Nano's default (2 per slot); `--plan`:
below. On Linux the program is `nibbler` (build.sh);
SIGINT, SIGTERM and SIGHUP stop it as Ctrl+C does on Windows, and the development checkpoint is
`/mnt/d/Models/Mistral-5-Nano-95B-A7B-Preview` (WSL's view of the same folder).

Master's server 0.4.7 (merged 2026-12-20): `cache_prompt` (above) reaches the Nano engine; `/metrics` `engine.cache`
is filled from the Nano engine's cache: `conversations` (slots holding one, a running request whose conversation
will be kept included), `idle` (kept, no request on it), `lookups` / `hits` / `tokens_reused` (requests matched with
the cache on and cache_prompt true, those that resumed, the prompt tokens not read again), `evictions` (a slot's
conversation replaced by a request that reused none of it), `snapshots_used` / `snapshots` (entries in use, slots x
`--snapshots`), `snapshots_taken`; `host_conversations`, `host_saves`, `host_restores` stay 0 (no host tier).
Master's server 0.4.8 (merged 2026-12-20): its new counters (`takeovers`, `forks`, `evictions_snapshots`,
`evictions_pages`, `evictions_branched`, `snapshots_thinned`) stay 0 here: one conversation per slot, resumed in place,
no shared pool to evict from. Its Linux loader pins the mapped regions (token embedding, K8 head) beside the reads by
default (`NIBBLER_PIN_OVERLAP=0`: first).
`/health` has `"memory"` (`gpu::held`). The start prints its parts' seconds (`nibbler: start ...`).
`--prompt-slice-ms` is accepted and ignored with the other Qwen options: the Qwen engine slices a prompt chunk by
layers and runs further slices until N ms have passed; the Nano engine runs one whole chunk per round, or
`--prompt-budget` rows of it while others write, which is its own knob for the same trade (writers' steps against the
reader's first token). Master's memory plan changes (graphs and headroom in plans, 8 snapshots per slot, the unified
KV cap) belong to src/engine's pool plan, which the Nano engine does not have (its `--plan`: below).

**`--plan` (2026-12-23).** With the options of a real start, `--plan` prints one line of JSON and exits 0 when the start
would go on, 1 when not: the Qwen server's keys, so the Nibbler app's memory picture reads it with the same parser
(`ServerMemory::parsePlan`). It reads the checkpoint's headers only and opens no CUDA context, so it runs beside a
running server. The context is the engine's own choice: `nano::plan_start` runs `fit_start` (src/nano/engine.cpp), the
function the start itself calls, on the machine as the start would find it: `gpu::system_memory()` (the share, every
process's use of it, the RAM), a nibbler server on `--port` counted as stopped (`gpu::server_on_port`,
`engine::without_server`, as the Qwen plan), plus what the process holds before the fit, the image encoder (its
layout computed from params.json as `Pixtral::load` lays it out) and the CUDA context (`kStartDevice`, 160 MiB,
measured). `need`: `device` = `deviceWeights` (the arena's weights and the load's staging, `deviceStaging`, freed after
the load) + `deviceEngine` (the forward pass's buffers and the CUDA context: `engineKvPool` the caches, `engineSlots`
the snapshots, `enginePrompt` a prompt chunk's work memory beyond a decode step's, `engineOther` the rest) +
`deviceVision` (0 with `--no-vision`); `deviceHeadroom` (not in `device`) the 0.5 GiB the fit keeps free; `freeShare`
the free memory the fit starts from; `pinned` = `pinnedTables` (the mapped token embedding, the K8 head with the head
screen) + `pinnedBuffers` (the load's read ring, the encoder's weights, patch staging and embedding cache). `plan`:
`context` (fitted), `contextAsked`, `slots`, `snapshots`, `kvTokens`, `kvGib`, `promptChunk`, `bytesPerToken`, `why`
(the start's own line when it shortens the context). `advice`: the share range by the Qwen plan's rule
(`engine::share_advice`, its minimum for the smallest start that goes on: 8,192 tokens, or the context asked for with
`--ctx-strict`) and a sentence when the share is off or the context is shortened. A refused start (`--ctx-strict`, or
unified memory without room for 8,192 tokens) answers `ok: false` with the start's own message. WSL: without a context
the GPU's use is not known (system_memory.h), so the plan counts the device as free and may promise more than the start
gets, as the Qwen plan does there.
Checked (Windows, the App's settings: `--slots 8 --ctx 262144 --trunk8 --head8 --head-screen --prompt-a8 2
--prompt-moe4 --kv8 --moe-sparse --mtp 1 --mtp-hot 32768 --copy 32 --snapshots 3 --snap-stride 8192`, plan then a real
start on port 8096): context 200,704 planned and taken (61.78 / 61.80 GiB free); `--no-vision` 221,184 and 221,184
(62.60 / 62.62 GiB free); `device` without the staging 7 MB (0.01 %) above the server's Dedicated Usage after the load
(16 MB with `--no-vision`), with it 0.8 % above; `pinned` 0.4 % below `/health`'s (0.05 % above with `--no-vision`).
`--ctx-strict` answers `ok: false` (exit 1). Beside that server running on the same port the plan gave the same
context in 0.3 s (the server's 61.6 GiB of the share counted as free); on another port `ok: false`. WSL (build.sh,
the copy in `~/models`): the full 262,144, the advice empty. The free memory moves by up to 0.2 GiB between starts (the desktop and
other programs), a step of 4,096 tokens x 8 slots is 0.18 GiB: a plan made minutes before a start can be a step off.
Master's servers 0.4.9 and 0.4.10 (merged 2026-12-21): `prediction` is one field and one path for both engines
(above); /v1/completions takes `logprobs` / `top_logprobs` in the chat form; `/metrics` `engine.cache` has
`snapshots_dropped` and the cache divergence counters of lever 47 (`divergences`, `divergence_tokens_lost`,
`divergence_last_at`, `divergence_last_ideal`), which stay 0 / 0 / -1 / -1 here: the Nano engine does not report
divergences yet (the FakeEngine does; `NIBBLER_CACHE_TRACE=1` logs one line per divergence an engine reports in
`Finish::divergence`). Qwen's new defaults (levers 39-42: kv8, r16, gdnc, hc2, a16, Key16, wide copy rounds, snap
stride 8192) do not apply: the Nano options keep their defaults (`--kv8` and `--snap-stride` off). The `--no-` forms of
those defaults, `--no-w4`, `--ngram-ssd` and `--ngram-cache-mib` are accepted and ignored with the other Qwen
options; `--no-kv8` keeps Nano's caches 16-bit, its default. The call guard (lever 46) and the `required` opening
that ends at "<function" belong to Qwen's call format: Mistral's forced opening stays `[TOOL_CALLS]` (src/chat).

## Start and stop Mistral 5 Nano (`tools/nano/start-nano.ps1`, `tools/nano/stop-nano.ps1`)

`start-nano.ps1` starts the newest build's nibbler.exe that has the Nano engine linked in (or `-Build name`) with
`--models D:\Models\Mistral-5-Nano-95B-A7B-Preview` on 127.0.0.1:8085 in a minimized window (`-Hidden`: none; the
output also goes to `build\<build>\nano-<port>.log`), keeps the system and the display awake while the server runs
(`SetThreadExecutionState` in the window, besides the engine's own power request: a standby while the GPU runs a model
bluescreens this Surface), waits until `/health` answers and records the server's PID, start time and path in
`%TEMP%\nibbler-nano-<port>.json`. A port in use by anything else is left alone (nothing started). `-Trunk8`,
`-Head8`, `-Slots n`, `-Ctx n`, `-Port n`, `-Listen`, `-ApiKey`, `-Fake` (tests: the fake engine, no GPU).
`stop-nano.ps1 [-Port n] [-Force]` stops only that recorded process (PID, start time and path must match) and its
window, and leaves a server with running requests alone without `-Force`. It asks for the clean stop first (the event
`Local\nibbler-stop-<pid>`) and kills the process only if it has not ended in 30 s. Both run in Windows PowerShell 5.1 and pwsh 7.

## Start and stop the Qwen server (`tools/start-nibbler.ps1`, `tools/stop-nibbler.ps1`, from the Qwen repository)

`tools\Start Nibbler.cmd` starts the newest build under `build\` (the folder with the newest `bin\nibbler.exe`) in its
own window, titled "Nibbler server :8085", and waits until `/health` answers (about 10-15 s), then prints the dashboard's address. The window shows the
server's output and stays open if the server ends, so an error stays readable; the output also goes to
`build\<build>\nibbler-<port>.log`. If the port already has a Nibbler server it says so and starts nothing. The
settings are the script's parameters: port 8085, context 196608 (fits the Surface's 32 GB GPU share with 8 slots),
8 slots, 127.0.0.1, no API key.

`tools\Stop Nibbler.cmd` stops the server on port 8085 and closes its window, but leaves it running while requests
are in progress (it lists them); `-Force` stops it anyway. Both run in Windows PowerShell 5.1 and pwsh 7:

```
pwsh -File tools\start-nibbler.ps1 -Build int17     that build instead of the newest
pwsh -File tools\start-nibbler.ps1 -Port 8086 -Ctx 131072 -Slots 4
pwsh -File tools\stop-nibbler.ps1 -Force
```

## Dashboard (`dashboard.html`, http://127.0.0.1:8085/)

A live page nibbler.exe serves itself at `/` and `/dashboard`: status, uptime, context and build; writing and reading
tok/s, requests running of the slots and agents working; charts of the speeds and of the requests running over the
last 5 minutes (a table view beside them); one card per slot (reading with its progress and cached part, writing
with tokens of the cap, t/s, draft acceptance, context; a request that just ended shows for 6 s); the finished
requests (from `/metrics`, kept by the page up to 50); the agents (`/api/agents`), and per agent a panel with its
task, thinking (folded), answer and tool calls as they stream, following the end unless scrolled up (`#agent=KEY` in
the URL reopens it; an agent whose request ended in an error shows `error` in red in the list and the panel's
head). One HTML file with inline CSS, JS and SVG that loads nothing from elsewhere (a policy header
says so too); `embed.cmake` compiles it into the exe as a generated header, so edit the .html and rebuild.

It reads only `/health`, `/props`, `/slots`, `/metrics`, `/api/agents` and `/api/agents/detail`, all from snapshots
and the monitor, never waiting for the launch thread: `/metrics` then `/slots` every 1.5 s, the agents every 3 s (6 s
while a panel is open; its detail every 1.5 s), `/props` every 30 s; about 2 requests per second, every 10 s (agents
30 s) while the tab is hidden. The speeds are llmtop's: the deltas of `/metrics`' totals plus the running slots; reading
is over its own time (the deltas of `totals.prompt_ms` plus the slots' `read_ms`), not the time between polls. With
`--api-key` the page itself loads without the key, asks for it at the first 401, keeps it in the browser's
localStorage and sends it as `Authorization: Bearer`. Without a key the Host check applies as on every route
(127.0.0.1, an IP, the PC's name); to open it from another PC, start the server with `--host 0.0.0.0` (and a key).

## Model view (`GET /api/routes`, `routes.h`, `Engine::routes`)

For the Nibbler App's grid, in Mistral 5 Nano's geometry: 28 MoE layers x 512 routed experts, top 10. Per token a
decode round ran through the model one record (engine_api.h `RouteRecord`, 584 bytes): `seq` (global, from 1, +1 per
record), `request` (the submit id), `slot`, `token`, and `experts[28][10]` (uint16), each layer's 10 experts in rank
order (rank 0 = largest router probability). The Nano engine records no routes today, so the view stays empty with it.

What a record shows: **the experts that processed token X** (whose outputs chose the token after X). A decode round
runs a slot's rows [anchor, d_1, ..]; row j processes the token at position p + j. The kept rows are exactly the
tokens that entered the sequence: the anchor (the previous round's last token, or the prompt's last token in the
first round) and the kept drafts (= the round's written tokens but its last). A kept leaf of the draft tree replaces
row 1 by the leaf's own row; forced rows (ThinkControl) are all kept. So a request's records are its last prompt
token, then every written token but the last one, which never runs through the model (src/engine/route_rows.h).
The newest written token's record therefore comes with the next round.

The answer, layer-major: `experts[l * 10 + k]` = layer l, rank k. `next` is the since of the next poll (one after the
last record returned, or where the log stands). `dropped` is true when records between since and the first returned
one are gone (the log keeps the newest 4,096, about 16 s at 256 tok/s) or since was ahead of the log (a server
restart: the newest 64 then). `text` is the token's own bytes as UTF-8 (part of a character becomes U+FFFD). Same
key rule as the other `/api` routes. The route is cheap: buffers per HTTP thread, one copy of the records out of
the log, about 1.4 KB of JSON per token.

`routes.h` is the log both engines use: a ring of 4,096 cells, each a seqlock of its own (record as atomic words),
one writer (the launch thread, never waits: 64 ns per record measured with the test pattern) and any readers (a cell
the writer lapped during the copy is skipped and counted as dropped). A read marks the log watched; the real engine
records only while it was read in the last 2 s, so with no viewer a round's host work is one clock read. On the GPU
the top-k kernel of every MoE layer writes the bytes into pinned mapped memory whether watched or not (no node, no
sync; src/engine/README.md "Model view"). The FakeEngine records every round (watched or not, for deterministic tests)
with synthetic routes: per layer 5 hot experts that drift (a rank moves every 48 tokens) and 5 that change per token.

## FakeEngine (`fake_engine.h`)

Deterministic: a launch thread with rows (slots), prompt read at `prompt_tok_s` with progress per 256 tokens,
`tokens_per_round` ids per round at `decode_tok_s`, cancel latched per round, a prefix cache of the last 16
conversations (cancelled ones kept). Replies in tekken ids, as Mistral writes them: for a fresh turn whose last
`[MODEL_SETTINGS]` asks for `high` or `max`, `[THINK]` thinking text `[/THINK]` first; then a call
`[TOOL_CALLS]name[ARGS]{"key": "fake"}</s>` to the first tool of `[AVAILABLE_TOOLS]` when the last turn is the user's;
else "Fake reply to a prompt of N tokens. " and a repeating paragraph, then `</s>`. A prompt that ends with a forced
opening gets the rest of that call. Directives in the prompt text: `fake:tokens=N`, `fake:nocall`, `fake:fail=N`,
`fake:think=N`, `fake:thinkend` (the thinking ends with `</s>`), `fake:loop` (one token forever inside the thinking),
`fake:calls=N` (N calls, to the first N tools, wrapping), `fake:callto=NAME` (the first call to NAME, a tool or not;
letters, digits, `_`, `-`, `.`), `fake:args=scalar` / `fake:args=broken` (the first call's arguments are `42`, or JSON
with a trailing comma), `fake:args=quotes` (they are `{"product": "a "fake" one"}`, the inner quotes without their
backslashes), `fake:strayargs` ("Plan:" and an `[ARGS]` before the first call), `fake:noargs` (the first call written
`name{...}` without `[ARGS]`), `fake:thinkcall=NAME` (the thinking opens with `[TOOL_CALLS]NAME[ARGS]{}`).
It honours `RequestSpec::one_call` and `think_calls` as the Nano engine does (`seen()` records both, the request's
id, its tokens written and whether it ended at the one-call stop; `FakeOptions::ignore_one_call` ignores one_call as
an engine may), and a prompt that ends with `[TOOL_CALLS]` gets the plan's next call (the turn's calls after its last
`[/THINK]` counted), so a pass that goes on from it writes what one request would.
With `FakeOptions::think_control` (`--fake-think-control`) it honours `RequestSpec::think` as described above.
`script(prompt, reply, info)` replays exact ids and logprobs (the golden tests). It checks media against Mistral's
image layout, and `seen()` gives the last 64 submissions (prompt length, ids, ThinkControl, `cache_salt`,
`cache_prompt`, `prediction`, the pictures' spans). Its prefix cache honours `cache_salt` as the real one does (only conversations with
the same salt), and `cache_prompt` false (no match, nothing kept); it fills `engine.cache`'s lookups, hits,
tokens_reused, evictions and conversations, and reports cache divergences (`Finish::divergence` and the
`divergences` counters) from the conversation with the longest common prefix, as Qwen's `ConvCache::find` does. Its
`Finish::prediction_accepted` is the prefix of its reply that equals
`RequestSpec::prediction`.

## Tests (`server_tests [model dir] [golden|routes|errors|stream|cancel|parallel|curl|dialects|details|order|think|security|curl2|agents|dashboard|vision|modelview|salt|nocache|prediction|divergence|toolrules|fetchguard]`, 10 s)

The model dir is the Mistral 5 Nano checkpoint folder (only its `tekken.json` is read; default `NIBBLER_MODEL_DIR`,
else `D:/Models/Mistral-5-Nano-95B-A7B-Preview`). 2026-12-23: 4,280 checks, 0 failed, 12-15 s (Linux 4,291). Two hooks of
`ServerConfig` serve the tests only: `answer_sent` (called right after an answer went out) and `ids_taken` (after each
batch of the engine's ids).

- golden: the 27 captured Basalt requests (tests/golden/basalt/agent and chat) encoded by the Mistral encoder, each
  with a scripted Mistral reply made from Basalt's answer (`[THINK]reasoning[/THINK]`, content,
  `[TOOL_CALLS]name[ARGS]args` per call, `</s>` unless cut) and made-up logprobs: key order, content, reasoning, tool
  calls (9-character ids, arguments), finish, usage (prompt and reply sizes), cached tokens, logprobs, stream chunk
  kinds against Basalt's, monitor records and llmtop's message split. 1,957 checks.
- routes (/props and the sampling a request gets: Mistral's defaults, a request's own fields; apply-template against the six prompts of tools/nano/chat_examples.json made by the Python reference,
  tokenize `</s>` = 2, detokenize), errors (32 refusals, none reaching the engine), stream (progress, keep-alive, stop
  strings, caps, thinking, calls, a forced named call scripted after `[TOOL_CALLS]read_file[ARGS]`, its opening
  streamed after the prompt's progress, a call whose name is no tool name as text (alone and before a real call, plain
  and streamed), logprobs, errors mid-stream, raw completions in Mistral form with and without a leading `<s>`,
  Basalt's answer shape), cancel (6 disconnects: slot free after median 17-19 ms, slowest 20 ms with 20 ms rounds,
  limit 250 ms; queued and plain; an exception on the request's thread while the engine writes: 500, one cancel,
  nothing left running, the next request 200; shutdown), parallel (12 streams on 4 slots; at least 100 status reads
  while a 32K-token read runs, a new connection each: median 0.3-0.4 ms, limits median 25 ms and p99 500 ms),
  curl.exe (HTTP/1.1 and 1.0 streams, plain, 2 MB body with `Expect: 100-continue`, aborted stream). routes also
  holds the request's thread 300 ms after its answer (`answer_sent`): /v1/status shows nothing in flight.
- dialects: the 27 goldens rewritten as Messages and Responses requests, plain and streamed (108 requests): the
  scripts match only identical prompt ids, so each must encode to the chat request's prompt; content, reasoning,
  calls, stop reason, input/output tokens; event order and sequence numbers; count_tokens equals the prompt ids. 1,164
  checks.
- details (Messages/Responses refusals, aliases, stop sequences, stateless ids, encrypted reasoning, JSON formats
  written into `[MODEL_SETTINGS]`, /slots `api`), order (tool order), think (answer room 321 tokens of a 600 cap,
  budget 50 = `[THINK]` + 50 + wrap-up + answer, opt-out, end token and loop in the thinking, forced named calls
  without thinking, required calls after the thinking and with the server's `[TOOL_CALLS]` when the model writes
  text, via chat, Messages and Responses, once with the server's passes and once with the engine's
  ThinkControl), security (16 Host/Origin cases, key bypass, timings_per_token, live monitor timings), curl2
  (curl.exe on Messages and Responses streams, count_tokens).
- agents: hand-made monitor records: a multi-turn conversation through every state, title requests joining (also
  one running beside the conversation's call), a summary continuing (and one with another system prompt not), a
  subagent of each kind, an error (also after a call, and a later request ending it), helper requests alone, a cut
  input (Anthropic `system`), cut first user messages (a string, a text part, a cut system prompt) beside title
  requests that must not lend their titles, cuts at every offset of an escape, the window, details and their wrapping
  (widths 30/10/9 and 0, CJK by columns, controls). Then the routes with the FakeEngine: a plain answer and a tool
  call, the follow-up joining, the detail, a running request's slot and state, an engine error (`fake:fail`), the
  refusals.
- dashboard: `/`, `/dashboard` and `/dashboard/` give the page (text/html, its marker, policy and cache headers; HEAD
  without a body), the routes it reads answer, it knows every agent state (error in red), it names no other site, a
  foreign Host gets 403 without a key; with a key the page loads without it while its data routes answer 401 without
  and 200 with it.
- vision (20 checks, the CPU fake encoder): /health, /props and /v1/models say images; 6 picture requests (chat data
  URL and string forms, two pictures, a picture in an earlier turn, Anthropic base64, Responses `input_image`) reach
  the engine in Mistral's image layout; text then a picture renders the picture first; the same picture keeps its
  key, another gets another; count_tokens counts the widened prompt; video, an https URL without fetching, file ids,
  a picture in an assistant message, broken bytes and `--no-vision` are 400 without reaching the engine; with
  fetching on, a loopback URL is 400 with the guard's sentence ("... 127.0.0.1 is not a public address;
  --image-fetch-private allows it"), before any connection and without reaching the engine.
- fetchguard (`fetch_guard_tests.cpp`, the same file as in the Qwen repo; 337 checks on Windows, 348 on Linux, about 2
  s): the address classifier on IPv4, IPv6 and every IPv6 form that carries an IPv4 address (mapped, translated,
  compatible, NAT64, 6to4; Teredo refused whole), this machine's own networks (interface addresses, on-link prefixes,
  the /64 around an IPv6 address, routes without a gateway; the system's list, one given in its place, and none, which
  refuses every address) and the list's cache (a failed read not kept, a stale list dropped), international names in
  their ASCII form, pin texts, IPv4-mapped proxy addresses, lookups, the guard's one sentence to the client and the
  address and its kind to the log, `proxy_for` against libcurl's rules, `resolve_redirect` against RFC 3986; then the
  fetcher with two picture servers of its own (127.0.0.1 as a private address, 127.0.0.2 taken as public by a test hook)
  and a recorder that plays proxy: twelve spellings of a private host refused with no request reaching the server, a
  name and an international name pinned to the checked address, https to a name sent to its checked address with the
  name as SNI, five redirects from the public server to private places refused on their hop, a connection to another
  address than the checked one refused (Windows after the one request, Linux at connect), this machine's addresses
  refused, `allow_private` fetching both, no network list refusing a public host; a TLS server (aia_tls_server.py, needs
  `python` / `python3` on the PATH or NIBBLER_PYTHON) whose certificate names issuer, OCSP and CRL URLs on the private
  picture server, which must get no request, by name and with `allow_private`; a lookup cut at its time limit, the limit
  of 32 lookups at once, and refusals from either not kept in the failure cache (an ordinary refusal kept); through a
  proxy unresolved and slow names refused, plain http asked for the checked address, https by its CONNECT target on
  Linux (by name on Windows); and on Linux `http_proxy` / `no_proxy`, a direct hop redirecting to a proxied one, and
  SOCKS 4, 4a, 5 and 5h.
- modelview (`routes_view_tests.cpp`): `/api/routes` with the FakeEngine: the form (28 x 10 distinct ids < 512 per
  record), one request's records against its written text (the prompt's last token first, then every written token
  but the end token), seq continuity while polling during a 600-token request, since 0 (newest 64), the 512 cap, a
  since ahead of the log, a lapped ring (dropped, then on without a gap), bad since values (400), the key rule.
- salt (`dialect_tests.cpp` `test_cache_salt`, 15 checks): `cache_salt` with the FakeEngine's prefix cache: an
  unsalted repeat hits, a salted request misses the unsalted cells, the same salt hits, another salt misses, `""` and
  `null` are no salt, three random salts all read cold; Messages and Responses carry the salt (cold, then a hit),
  completions hands it to the engine; a number is refused (400).
- nocache (`dialect_tests.cpp` `test_cache_prompt`, master's section): `cache_prompt` false reads a cached prompt
  cold and keeps nothing, true and null cache as before, with and without a salt; Messages, Responses and completions
  hand it over; non-booleans are refused (400).
- prediction (`dialect_tests.cpp` `test_prediction`, 15 checks): no prediction gives no `completion_tokens_details`.
  The string form and the text-part form reach the engine as the plain-text tokens (parts joined), with the same reply.
  The usage counts add up to the prediction's length. The FakeEngine accepts the prefix of its reply that equals the
  prediction (`seen().prediction`). Control-token names stay text. A streamed request with include_usage carries the
  counts. Eight odd shapes (null, a string, a number, another type, a non-string content, no content, non-text parts,
  empty text) are ignored with 200. /v1/completions hands it over as well; Messages and Responses ignore it.
- divergence (`dialect_tests.cpp` `test_cache_divergence`, master's section, lever 47): with the FakeEngine's cache, a
  conversation sent back as written resumes at the ideal point and counts nothing; a retry counts nothing; an edited
  earlier assistant turn counts one divergence at its first changed token; another conversation sharing the opening
  counts nothing; `/metrics` shows the counters.
- toolrules (`tool_rules_tests.cpp`, GitHub issue #8, 305 checks): how many calls a reply gets, with the FakeEngine
  writing three (`fake:calls=3`): on chat, `tool_choice` auto / required / named against `parallel_tool_calls`
  true / false / null / absent and one tool or several, at effort low and high (the thinking first), plain and
  streamed, with the server's passes and with the engine's ThinkControl, and that `one_call` reaches the engine; on
  Messages `tool_choice` auto / any / tool with and without `disable_parallel_tool_use`, on Responses
  `parallel_tool_calls`, plain and streamed (the streamed items against the completed response); non-booleans 400 on
  all three. The next turn after a cut reply continues the cached conversation (cached = prompt + reply, no
  divergence), where the cut without the engine's stop costs one. A call to an unknown tool (`terminal`) is a call on
  all three APIs, plain and streamed, and its text with `--unknown-calls-as-text`; also a name over several tokens, a
  dotted one, after the thinking under `required`, and as the first of three under `parallel_tool_calls: false`. Calls
  stay text without tools and under `tool_choice` none. Where the one-call stop meets the rest, on all three APIs, plain
  and streamed:
  - A first call that went out as text (`--unknown-calls-as-text`, a 130-character name): its text, then the next
    call, in one pass that the engine's stop at the call after it ends (lever 70).
  - The cap right at that `[TOOL_CALLS]`: the text alone, `length`, `completion_tokens` = `max_tokens`.
  - First-call arguments that are no JSON (`fake:args=scalar`, `fake:args=broken`), also under a named choice: the
    call as written, no second one (the engine's stop used); on Messages without streaming the model's text and
    `end_turn`.
  - Arguments whose quotes lack their backslashes (`fake:args=quotes`, pull request #17): mended on all three APIs,
    plain and streamed, as the only call, before a second one, under `required`, a named choice and one call at most,
    with and without `[ARGS]`; cut by the cap as the model wrote them.
  - An `[ARGS]` in the text before the call (`fake:strayargs`): the text, then the call, in one pass.
  - A first call written `name{...}` without `[ARGS]` (`fake:noargs`, JSON and broken JSON): cut by the server at the
    second call's `[TOOL_CALLS]`, the engine's stop unused.
  - A pass that starts at the server's `[TOOL_CALLS]` (required, `fake:nocall`, two calls): the stop at the second.
  - An engine that ignores one_call (`ignore_one_call`): the server's own cut, one pass.
  - The server's thinking pass keeps one_call.
  - No one_call without tools or under `tool_choice` none.

  A call in the thinking (`fake:thinkcall`) under `required`, with the server's passes and with ThinkControl, one call
  or several: thinking text, the call after it, `think_calls` false at the engine; text after such thinking still gets
  the server's `[TOOL_CALLS]`; without tools the thinking budget still ends the thinking and `reasoning_tokens` counts
  it. A call to a name no client offered without tools, between
  "Let me look.\n\n" and "\n\nDone.": the answer as written, white space included, plain and streamed.

  Lever 70 (scripted, names with spaces): a call in the thinking that went out as text leaves the thinking open, so
  its budget (8) ends it with the wrap-up, with ThinkControl and with the server's passes; under
  `parallel_tool_calls: false` a text call, a thinking and two calls give the first call in one pass ended by the
  engine's stop at the second, also under `required` with a `[TOOL_CALLS]` in that thinking (thinking text).

The GPU scripts below were written for the Qwen server and are not ported to Mistral 5 Nano.

- `vision_real.py nibbler.exe --model-dir ... --drafter-dir ... --w4-file ...` (GPU, through tools\gpu.ps1 with
  `-Is -TimeoutSec 240`): the real tower and engine on port 8099: /props, a drawn picture (a red circle left of a
  blue square, 640 x 400 PNG as a data: URL) whose answer must name both, and the resend a cache hit. 2026-12-11
  (build w67g, the engine as it was on pr-vision then): ready in 109.5 s (checkpoint from the USB SSD), 281 prompt
  tokens read in 123 ms, first request 771 ms in all, the tower 25.8 ms for 240 rows; "On the left, there is a
  **red circle**. On the right, there is a **blue square**."; resent 458 ms, a cache hit, the same answer.
- `think_real.py nibbler.exe check` (M8; GPU, through tools\gpu.ps1 with `-Is`): the think cases against the REAL
  engine on port 8098 (started and stopped by the script): answer room (cap 200: 84 + 16 reasoning tokens),
  budget 50, Messages `budget_tokens`, Responses reasoning tokens, a forced named call after the wrap-up, a forced
  required call after the model's own `</think>`, a loop of one token (`--thinking-loop 32`, if the model repeats);
  each must be one engine pass (counted from the `NIBBLER_TRACE` request lines). `think_real.py nibbler.exe measure
  on|off [N] [budget]`: the measurement below. The engine-level cases are `forward_tests think` (src/engine/README.md).
- `doc_cache_real.py nibbler.exe [tokens=100000] [reply=4] [cold=N]` (2026-12-17; GPU, through tools\gpu.ps1 with
  `-Is -TimeoutSec 300`, port 8097): "a new question about the same long document": request 1 = system + ~100K tokens
  of the repo's sources + question A, request 2 a new conversation with question B, 2' request 1 continued with B,
  3 a new conversation with question C, then request 2 read cold (cache_salt) and its reply compared; then cache_salt
  on request 1 (salted repeat cold, same salt hits, another salt cold, same reply). Prints cached tokens, the
  engine's prompt_ms and the client time per request (table in src/engine/README.md "Snapshots along long reads").
  `cold=N`: only N cold reads (a fresh salt each), for A B B A runs of a read option.

## Known limits

- Not implemented: grammar (`response_format` / `text.format` JSON reach the model only as `[MODEL_SETTINGS]`, custom
  tools with a grammar get it only as description text), `logit_bias`, video, logprobs on Messages and Responses, `OPTIONS` (CORS preflight), Anthropic
  `signature` checks (we send ""), Responses `store` (always false) and stored responses.
- Without `Engine::think_control()` the thinking's ends cost a second pass, i.e. a new prompt read of the kept ids
  unless the engine reuses its cache. The Nano engine has no think control yet, so with it every budget, loop or
  end token inside the thinking costs such a pass.
- With ThinkControl and logprobs, the ids the engine wrote itself carry logprob 0 (no alternatives).
- The Video repo's llmtop finds nibbler only when pointed at it (`-Llama 127.0.0.1:8086`); it detects Basalt by
  process name. The dashboard (above) replaces it for Nibbler.
