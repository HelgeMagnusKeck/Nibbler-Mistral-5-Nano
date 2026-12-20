# 14 - What the clients need from the server API

The HTTP API the Nibbler server must offer so that the existing clients keep working unchanged when they are
pointed at it instead of Basalt 0.7.1: Cline, OpenCode (through the LiteLLM controller), llmtop and the speed test.
Basalt's behaviour is the reference: what works against it today must work against us.

Every statement names its source in square brackets and says how sure it is; `LIVE` means measured here on
2026-12-07 against the running Basalt. `REQUIRED (client)` and `OPTIONAL` say who needs an item. The key to
all tags, the file paths and the measuring command are at the end of this file ("Key to the tags").
`[FC n]` marks a statement that the fact check of 2026-12-07 changed or added; `n` is the item in the last section,
"Verification (fact check)".

## 1. Summary: the ten facts that matter most for speed

1. An agent sends the whole conversation again with every request (context 524,288 tokens), so the wait is decided by how much of the prompt is found in a KV cache; the API shows it as `cached_tokens` and `timings.cache_n`. [O L151-154; S L2642; LIVE out/e_nomodel.json]
2. The prompt begins with a system turn the server writes (the effort sentence, then the tool list), so a request with another effort or without tools shares about ten tokens with its conversation: several conversations must stay cached at once. [LIVE out/tok_*.json, out/tmpl_tools.json]
3. The prompt must equal the official encoder's rendering byte for byte, down to Python's JSON style, and it must be tokenized piece by piece as the encoder cuts it: no token reaches across two of its segments (2.9, rule 9). Basalt's `POST /apply-template` renders any request in 2 ms without the GPU and is the test oracle for the text, not for the tokens. [ENC L324-329, L602-606, L635-664; Q4 L35-58; LIVE out/t_args.json; FC 1]
4. All work before the first GPU kernel is CPU work on a large body: Basalt's routes need 4 to 5 ms to parse and render a 209 KB request and 23 to 47 ms to tokenize 58,058 tokens; tokenizing only the new messages removes nearly all of it. [LIVE req/big_tmpl.json, req/big_tok.json]
5. Basalt reads small additions slowly: 12 to 224 new tokens took 46 to 183 ms, against 0.15 ms a token at its bulk rate of 6,500 tok/s; agent turns are small additions, so this is the first-token time to beat (few samples, no warm prefix). [LIVE, see 2.15; AG]
6. Basalt sends one event of 222 bytes per token, each flushed alone; no client needs that, so one event per decode step is enough if `timings` rides on every event. [H L1038-1043; LIVE out/c_busy.sse; ST L623-628, L647-661]
7. The decode loop must never wait for a client: readers go at their own pace, and Basalt notices a client that left only by a poll every 0.5 s or by a failed write. [H L367-374, L1045-1047]
8. A request must be checked completely before it costs GPU time: Basalt refuses a bad field in 2 ms and an oversized request in 13 ms, but a body without `messages` ran for 30 s and 4,110 tokens. [LIVE out/e_*.json, out/monitor_nomessages.json]
9. The engine is judged mostly by the server's own `timings`: the speed test reports `predicted_per_second` and `prompt_per_second`, both on the engine's clocks, and `completion_tokens` also counts `</think>` and the end token. Two results are not the server's to shape: the total of a test with several requests at once is all `predicted_n` divided by the seconds on the client's clock, and the slowest and fastest second come from the client's own count of text chunks (2.13). [ST L647-662, L697-702; S L2638-2653; BE; LIVE out/c_stream.sse; FC 8]
10. Status polling never stops: once a second llmtop reads `/slots` (26 KB), `/metrics` (31 to 36 KB), the monitor list and the full record of every running request (`/props` only once, and again after a failed read), so these answers must come from snapshots, away from the decode thread. [TOP L344-432, L648-667; LIVE; FC 3]

## 2. Findings

### 2.1 Who talks to the server, and how

| Client | Way to the server | What it calls | Source, sureness |
|---|---|---|---|
| Cline 4.1.28 (VS Code) | directly: base URL `http://127.0.0.1:8085/v1`, provider `openai-compatible`, model `qwen4-basalt-nvfp4`; a key is stored for the provider, so every request carries `Authorization: Bearer <key>` | `POST /v1/chat/completions`, streamed, with `stream_options.include_usage` true, tools as `tools`, the cap as `max_tokens`, and with today's settings `reasoning_effort` `high` (2.8) | CS; CL @2464300 (header), @2466000-2469200 (body), @7529300 (`includeUsage`), @7513900 (effort). Code path read (source); the request on the wire was not seen (question 1) [FC 10] |
| OpenCode | to the controller `http://127.0.0.1:4000/v1` (LiteLLM), which calls `http://127.0.0.1:8085/v1/chat/completions` as an OpenAI server, model `qwen4-basalt-nvfp4`; the controller's key for this server is the word `none` | the same route; output limit 32768 tokens (sent as `max_tokens`, likely); OpenCode waits up to 1800 s for the answer's headers (`headerTimeout`) | OC L17-41; CTL L16, L61, L78-91; sure for the config, the wire was not seen |
| start-controller.ps1 | directly | `GET /health`, wants `status` equal to `ok` | CTL L188-191; sure |
| llmtop.ps1 | directly, GET only | every second: `/slots`, `/metrics`, `/api/monitor`, and `/api/monitor?id=` for every running request. `/props`: once, after the first good `/slots`, and again only after a failed poll | TOP L344-432, L648-667; sure [FC 3] |
| speed-test.ps1 | directly | `GET /props` and `GET /slots` every 2 s; `POST /v1/chat/completions` streamed, up to 64 at once | ST L411-417, L427-443, L449-459, L463-478, L604-662; sure |
| dashboard_activity.py | inside LiteLLM | reads the chunks LiteLLM got from the server | ACT L303-349; sure |

What LiteLLM changes on the way (all `source`):

- It adds `stream_options: {"include_usage": true}` to a streamed request that does not have it, and removes the
  usage chunk again for a client that did not ask. [LL proxy/common_request_processing.py L714-745]
- It passes `reasoning_effort` on for a model name the OpenAI provider does not know. [LL
  llms/openai/chat/gpt_transformation.py L1048-1053]
- It does not pass the client's headers on: that needs `forward_client_headers_to_llm_api`, which the controller's
  config does not set. So OpenCode's session id (`x-opencode-session-id`) never reaches the server; a conversation
  can only be recognised by its prompt. [LL proxy/litellm_pre_call_utils.py L2047-2050; CTL L92-123]
- The controller retries twice and gives a request 1800 s (`num_retries: 2`, `request_timeout`). [CTL L21, L99-103]
- Its stream reader skips comment lines, stops at `[DONE]` and raises on a data object that has `error`.
  [OA L412, L72, L188, L96, L217]
- After `[DONE]` the reader (the async one LiteLLM uses) reads on until the body ends, but only when the answer is
  `HTTP/1.1`; with Basalt's `HTTP/1.0` it stops at once. [OA L187-194] source [FC 11]

Names in use today: port 8085, model `qwen4-basalt-nvfp4`. [CS; CTL L16; OC L24]

### 2.2 Transport

- Basalt answers with `HTTP/1.0` and closes the connection after each answer. An event stream has no length; it ends
  when the connection closes. All four clients work with this today. `REQUIRED`: nothing more than this.
  [H L156; LIVE out/c_stream.headers.txt] sure
- JSON answers carry `Content-Type: application/json` and `Content-Length`; chat answers also `X-Request-Id` with the
  completion id. [H L433-444, L195; LIVE out/c_nonstream.headers.txt] sure. The header is `OPTIONAL` (Cline reads
  `x-request-id` for its error reports: CL near @10827455, source).
- Stream answers carry `Content-Type: text/event-stream`, `Cache-Control: no-cache`, `X-Accel-Buffering: no`,
  `X-Request-Id`. Lines end with LF only; every event is `data: <one JSON object>` plus an empty line; text is
  UTF-8, not escaped to ASCII. [H L965-974, L1042; LIVE out/c_stream.sse] sure
- Request bodies come with `Content-Length` or chunked, up to 256 MiB; a body that stops arriving for 60 s is
  given up. [H L279-294, L95; S L211] source
- Key: none is set today (`/health` says `"api_key": false`). Then every request passes, also one that sends
  `Authorization: Bearer none`, as LiteLLM likely does (its key for this server is the word `none`: CTL L18, L61,
  L84), and Cline's, which sends its stored key the same way (CL @2464300, source). With a key set, Basalt takes
  `Authorization: Bearer <key>` or `x-api-key`; `/health` is answered without one even then (H L558-567).
  `REQUIRED (LiteLLM, Cline)`: ignore an `Authorization` header when no key is set.
  [H L452-460; LIVE out/c_unknown.json, sent with that header] sure
- A client that closes the connection cancels its request: Basalt polls the socket every 0.5 s and also stops when a
  write fails. `REQUIRED (Cline, speed test)`: both stop a run by closing the connection (likely for Cline).
  [H L367-374, L1045-1047] source
- Two kinds of waiting, both kept alive with a comment line `: keep-alive` every 10 s. [FC 4]
  (a) Waiting for the model itself (it is still loading, or another model is being swapped in): the request waits
  before its prompt is rendered, and after 10 s of this a stream gets its headers and the first comment line. With
  the one model loaded this never happens: the turn is granted at once. [H L331-364; R L270-286; S L69] source
  (b) Waiting in the engine process: prompt reads and admissions to a slot go one at a time there (a long read
  gives way to a waiting prompt of at most half its length, at most twice), and with more requests than
  `total_slots` a request waits for a free slot. The engine has counted the prompt by then, so the headers and the
  role chunk are out, and the comment lines follow until the request's turn comes. [EP L474-475, L1343-1380,
  L1417-1435, L1481-1489] source, not exercised
  Silence can end a request on the client's side: Cline's bundle names undici's `UND_ERR_BODY_TIMEOUT` and
  `UND_ERR_HEADERS_TIMEOUT` among the failures it retries (CL @10828300). How long undici waits by default was not
  checked (300 s each: UNVERIFIED). OpenCode's provider is set to wait 1800 s for the headers (OC L20).
- The request target: the query string and a trailing slash are ignored, so `/v1/chat/completions/?x=1` is the chat
  route. The chat route exists only under `/v1`. [H L109-112, L620] source [FC 11]
- `Expect: 100-continue` is never answered: Python's HTTP server sends `100 Continue` only when it speaks HTTP/1.1,
  and Basalt speaks 1.0. A client that sends the header then waits for its own timeout before it sends the body.
  Which of the four clients sends it was not checked (UNVERIFIED); our server should answer it at once.
  [PY L383-389; H L156] source [FC 11]
- If our server answers `HTTP/1.1`, it must still end every body (close, or a last chunk): LiteLLM's reader waits
  for the end of the body after `[DONE]` on HTTP/1.1 (2.1). [OA L187-194] source [FC 11]
- Without a key Basalt checks two headers. `Host` must be an IP address, `localhost`, a name ending in
  `.localhost`, one of the server's own names, or missing: else 403 with the type `forbidden`. A POST under `/v1/`
  or to `/tokenize` and `/detokenize` that carries an `Origin` header (a web page) must come from an allowed origin
  (else the same 403) and must be `application/json` (else 415, `{"error": {"message": "send application/json"}}`).
  The four clients use `127.0.0.1` and send no `Origin`: both checks are OPTIONAL. The running Basalt listens on
  `127.0.0.1` only (its start line has `--host 127.0.0.1`), so all its clients are on this PC.
  [H L203-217, L300-317, L621; SEC L149-175; the process list of 2026-12-07] source [FC 11]

### 2.3 Every route

Basalt's routes, from H L463-616 (GET) and H L617-821 (POST).

| Method and path | Need | Answer |
|---|---|---|
| `POST /v1/chat/completions` | REQUIRED (Cline, OpenCode through LiteLLM, speed test) | 2.4 to 2.7 |
| `GET /health` (also `/api/health`) | REQUIRED (start-controller.ps1) | 2.11 |
| `GET /props` | REQUIRED (llmtop, speed test) | 2.11 |
| `GET /slots` | REQUIRED (llmtop, speed test) | 2.11 |
| `GET /metrics` | REQUIRED (llmtop, for the finished-request lines and the speeds) | 2.12 |
| `GET /api/monitor`, `GET /api/monitor?id=<id>` | REQUIRED (llmtop, for the agents view) | 2.12 |
| `GET /v1/models` (also `/models`), `GET /v1/models/<id>` | OPTIONAL (the speed test reads `/models` only from a router: ST L429-430; OpenAI clients may list models) | 2.11 |
| `POST /apply-template`, `POST /tokenize`, `POST /detokenize` | OPTIONAL (no client; they make our tests easy) | 2.14 |
| `POST /v1/completions`, `/v1/responses`, `/v1/messages`, `/v1/messages/count_tokens`, `/api/v1/generate`, `/api/extra/generate/stream`, `/api/extra/tokencount` | OPTIONAL | other API families, not described here |
| `POST /v1/answer_now`, `/api/monitor/clear`, `/load`, `/unload`, `/sleep`, `/wake`, `/v1/load`, `/v1/unload`, `/models/load`, `/models/unload`, `/api/pricing`, `/api/totals-reset`, `/v1/vram`, `/v1/trace` | OPTIONAL | control routes of Basalt's own page |
| `GET /`, `/api-monitor`, `/web/*`, `/fonts/*`, `/status`, `/v1/status`, `/api/logs`, `/api/logs/stream`, `/api/state/stream`, `/api/extra/version` | OPTIONAL | Basalt's own page and its data |
| `OPTIONS *` | OPTIONAL (browser pages only; Cline runs in Node) | CORS headers, H L396-415 |

### 2.4 POST /v1/chat/completions: the request

The body is one JSON object; anything else is a 400 "send a JSON object". An empty body counts as `{}`, and so as
a request without messages (2.10) [H L654; FC 11]. Unknown fields are ignored: a request
with `some_unknown_field`, `verbosity` and `user` was answered normally. `REQUIRED (Cline)`: its SDK spreads provider
options into the body. [H L656; CL @2466500; LIVE out/e_array.json, out/c_unknown.json] sure

| Field | What Basalt does with it | Need |
|---|---|---|
| `model` | With one model: may be missing, and any non-blank name is served; the answer names the served model, never the requested one (the monitor record keeps the requested name, 2.12). Only a blank name, or a value that is not a string, is a 404 with the code `model_not_found`. [H L769-783, L976-987; R L165-174; M L99; LIVE out/e_nomodel.json, out/e_othermodel.json] sure for the names; the 404: source [FC 11] | REQUIRED (Cline and LiteLLM send `qwen4-basalt-nvfp4`; the speed test sends none to a plain server: ST L472) |
| `messages` | A list of objects, each with a non-empty string `role`. Roles: `system`, `developer` (same as system), `user`, `assistant`, `tool`; any other role is a 400 from the encoder. A missing list (also `null`) is NOT refused (2.10). [F L563-575, L678-714; ENC L221-229] sure; the other roles: source | REQUIRED (all) |
| message `content` | A string, null, or a list of parts. Text parts (`text`, `input_text`) are joined with nothing between them, but each part is tokenized on its own (2.9, rule 9) [FC 1]. Image parts: `image_url`, `input_image`, `image`; video parts exist too. [F L86-106; Q4 L40-42; ENC L683-712; LIVE out/t_latesys.json] sure for the text; the tokenizing: source | text REQUIRED (all); images: question 5 |
| assistant message | `reasoning_content` (a string, else a 400; an empty one counts as none), `tool_calls[]` with `id`, `function.name` (a non-empty string, else a 400), `function.arguments` (JSON as text; an object is taken too). A field named `reasoning` is NOT read by Basalt: the thinking of that turn is dropped and the turn is rendered with an empty think block. Only the official encoder takes `reasoning` as a second name, and Basalt's front end never hands it that field. [F L664-675, L690-713; ENC L231-234, L559-600] source [FC 7] | REQUIRED (Cline, OpenCode: every tool loop sends its history back; Cline's SDK writes exactly these fields: CL @2459000) |
| tool message | `tool_call_id`, `content`. [ENC L387-391, L507-557] | REQUIRED (Cline, OpenCode) |
| `tools` | A list of `{"type":"function","function":{"name","description","parameters"}}`; a bare function object is taken too. Every tool needs a non-empty string name, and `parameters`, if there, must be an object: else a 400. [F L616-637, L716-717; ENC L667-680] | REQUIRED (Cline: CL @7574100; OpenCode). Cline 4.1.28 has no mode that writes its tools as text: the words of the old XML tool format (`XML-style tags`, `<read_file>`, `<attempt_completion>`) do not occur in its bundle, and its request builder always hands the tools to the SDK (search over CL; source) [FC 10] |
| `tool_choice` | `auto` (also when missing), `none`, `required`, or one named function; a bad value, `required` without tools, or a name the request does not offer is a 400 before any byte is sent. `none` leaves the tools out of the prompt, so the prompt no longer starts like the rest of its conversation. `required` or a name makes the server write the opening of the call itself: after the thinking, or at the end of the prompt with thinking off. [H L1008; F L987-1034] source [FC 11] | REQUIRED to accept (Cline's SDK has the field: CL @2466500); `auto` is enough for a start (likely) |
| `stream` | true: an event stream (2.6); else one JSON answer (2.5). | REQUIRED (Cline, OpenCode, speed test stream) |
| `stream_options.include_usage` | true: the counts come in a chunk of their own at the end. Must be an object with a boolean. [O L34-49] | REQUIRED (Cline sends it: CL @2469100; LiteLLM adds it) |
| `max_tokens`, `max_completion_tokens` | The most tokens to write, thinking included. Of the two, the first that is not 0 counts, and `max_completion_tokens` is looked at first. Missing, 0 or -1: all the room left. Anything but a whole number, or one below -1, is a 400 (also `1536.0`). Prompt + cap + 8 over the context: a 400 (2.10). With thinking on, a part of the cap is kept for the answer (2.8). [H L119-132, L1016; S L1540-1559; P L12-29; LIVE out/e_toobig.json] sure for the fit; the rest: source | REQUIRED (speed test and OpenCode send `max_tokens`: ST L468, OC L37; Cline sends `max_tokens` too: it renames the field to `max_completion_tokens` only for model names like `o1`, `o3`, `o4` or `gpt-5` to `gpt-9`, and `qwen4-basalt-nvfp4` is none of them: CL @7529300 `transformRequestBody`, @7478046, @7667103, source) [FC 10] |
| `reasoning_effort` | 2.8 | REQUIRED (OpenCode: OC L31-34; speed test: ST L475; Cline: CL @7513900, @2466000, source) |
| `chat_template_kwargs.enable_thinking` = false | thinking off (2.8) | REQUIRED (speed test without an effort: ST L476) |
| `reasoning` (`enabled`, `effort`), `enable_thinking`, `reasoning_budget`, `chat_template_kwargs.thinking`, `.reasoning_effort`, `.preserve_reasoning` | more spellings of the same switches. [F L718-743] | OPTIONAL |
| `temperature`, `top_p`, `presence_penalty` | Sampling. Without them: temperature 1.0, top_p 0.95, top_k 20. A value out of range is a 400. [GEN; LIVE props.json; H L1011] | REQUIRED (OpenCode's `off` variant sends 0.7, 0.8 and 1.5: OC L34) |
| `seed` | fixes the sampling | REQUIRED (speed test sends 42 so that runs can be compared: ST L469) |
| `top_k`, `min_p`, `frequency_penalty`, `repetition_penalty`, `stop`, `logit_bias`, `logprobs`, `top_logprobs`, `response_format`, `user`, `session_id` | [H L1009-1025] source | OPTIONAL (question 6 for `response_format`) |
| `n` | must be 1, else a 400. [O L26-31; LIVE out/e_n2.json] sure | - |
| `cache_prompt`, `timings_per_token` | `cache_prompt` is honoured the llama.cpp way (servers after 0.4.6; before, it was taken and ignored): missing, `null` or `true` uses the conversation cache as always; `false` reads the whole prompt cold (`cached_tokens` 0, the vision tower runs for every picture) and keeps nothing of the request (no snapshots, its conversation dropped at the end, its tower rows not stored), so it cannot push real conversations out of the cache or its host tier; not a boolean: a 400. Also in the Completions, Messages and Responses bodies. `timings_per_token: true` puts the running `timings` in every streamed chat chunk; without it they come once, on the finish chunk (src/server/README.md). [ST L465; LIVE out/c_stream.sse] sure | REQUIRED to accept (speed test sends both: ST L469-470) |
| `cache_salt` | Nibbler's addition (vLLM's name; servers from 2026-12-17): an optional string. Requests share cached prompt cells only with requests of the same salt; absent, `null` or `""` is no salt (unsalted requests share with each other); not a string: a 400. A fresh random salt per request gives a cold read of the whole prompt (`usage.prompt_tokens_details.cached_tokens` 0), the honest way to time reading; a user's id as the salt keeps users apart. Also in the Completions, Messages and Responses bodies. The vision tower's rows are kept by a hash of the picture's bytes, apart from the salt: to time the tower too, send different bytes, or `cache_prompt: false`. [src/server/README.md, `generate.cpp`] source | OPTIONAL |
| `return_progress` | true: progress chunks while the prompt is read (2.6). Must be a boolean. [O L17-24, L83-97] sure | REQUIRED (speed test's live reading display: ST L629-642) |

Order of the checks: all of the above are checked, the prompt is rendered and the engine has counted its tokens,
before the first byte of an answer is sent; the handler holds the first events back until the count is there. So
every such error is a plain HTTP error, also for a streamed request.
[H L1007-1036; P L136-162; EP L1428-1433; LIVE out/e_stream_badeffort.json] sure

One exception [FC 4]: a stream that had to wait more than 10 s for the model to load has its headers out already
(2.2). What fails after that (`logit_bias`, the rendering, the context fit) arrives as an error chunk with status
200 (2.6), with the `error` object the HTTP error would have had. With one loaded model this does not occur.
[H L1023-1026, L417-427, L433-437] source

### 2.5 The answer without streaming

Recorded (LIVE out/e_othermodel.json; the request asked for 4 tokens with thinking off):

```json
{"id": "chatcmpl-b6aaddd8b2134bc2b74e49fe", "object": "chat.completion", "created": 1796673882,
 "model": "qwen4-basalt-nvfp4",
 "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hi there! "}, "finish_reason": "length"}],
 "usage": {"prompt_tokens": 26, "completion_tokens": 4, "total_tokens": 30,
           "prompt_tokens_details": {"cached_tokens": 0}},
 "timings": {"cache_n": 0, "prompt_n": 26, "prompt_ms": 93.8, "prompt_per_token_ms": 3.608,
             "prompt_per_second": 277.2, "predicted_n": 4, "predicted_ms": 57.8, "predicted_per_token_ms": 14.45,
             "predicted_per_second": 69.2, "draft_n": 6, "draft_n_accepted": 3}}
```

- `id`: `chatcmpl-` plus 24 hex digits; the same value is in `X-Request-Id`. [H L1021; LIVE] sure
- `message.content`: the answer text, or `null` when there is none. `message.reasoning_content`: only present when
  the model thought (missing with effort off). `message.tool_calls`: only present with calls, each
  `{"id": "call_<24 hex>", "type": "function", "function": {"name": "...", "arguments": "<JSON as text>"}}`.
  [O L173-220; LIVE out/e_nomodel.json has `reasoning_content`, out/c_nonstream.json has none] sure, tool calls source
- Without streaming `arguments` is the whole object written in Python's JSON style, with a space after every comma
  and colon (`{"a": 2, "b": 3}`) and letters outside ASCII kept; a stream delivers the compact form of 2.7. Both
  are valid JSON. A call the token cap cut off is left out of the answer. [O L104-106, L140-143, L199-202] source
  [FC 5]
- `finish_reason`: `stop`, `length` (token cap or no room left) or `tool_calls`. [O L52-55, L146-150]
- `usage`: REQUIRED (Cline reads `prompt_tokens`, `completion_tokens`, `total_tokens`,
  `prompt_tokens_details.cached_tokens`: CL @2472300; the dashboard callback the same: ACT L303-308).
  `completion_tokens` counts every generated token, control tokens included (2.6).
- `timings`: REQUIRED (speed test), see 2.13. OPTIONAL for the others. Basalt leaves the field out when the engine
  reported no clocks for the request. [O L157-158, L218-219; S L2638-2641] source [FC 9]
- Need of this form: OPTIONAL for the four clients' main work (they stream); the speed test uses it once to make a
  router load a model (ST L562-570), which does not apply to a plain server. It is the standard form, and cheap.

### 2.6 The stream, event by event

Recorded stream (LIVE req/c_stream.json: effort `low`, `include_usage` true, `return_progress` true, 36 prompt
tokens, 22 generated). `E` stands for the four fields `id`, `object`, `created`, `model`, which are the same in
every chunk of a stream; blank lines between events are left out; repeats are counted in brackets.

```
data: {"id": "chatcmpl-655bfc122b8342739bc1c494", "object": "chat.completion.chunk", "created": 1796673817, "model": "qwen4-basalt-nvfp4", "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null}]}
: keep-alive
data: {E, "choices": [{"index": 0, "delta": {"role": "assistant", "content": null}, "finish_reason": null}], "prompt_progress": {"total": 36, "cache": 0, "processed": 8, "time_ms": 36}}
   (7 more comment events)
   (6 more progress events)
data: {E, "choices": [{"index": 0, "delta": {"reasoning_content": "The"}, "finish_reason": null}]}
data: {E, "choices": [{"index": 0, "delta": {"reasoning_content": " user"}, "finish_reason": null}]}
   (9 more reasoning events)
data: {E, "choices": [{"index": 0, "delta": {"content": "7"}, "finish_reason": null}]}
data: {E, "choices": [{"index": 0, "delta": {"content": " times"}, "finish_reason": null}]}
   (7 more content events)
data: {E, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": null, "timings": {"cache_n": 0, "prompt_n": 36, "prompt_ms": 122.4, "prompt_per_token_ms": 3.4, "prompt_per_second": 294.1, "predicted_n": 22, "predicted_ms": 178.8, "predicted_per_token_ms": 8.127, "predicted_per_second": 123.0, "draft_n": 14, "draft_n_accepted": 6}}
data: {E, "choices": [], "usage": {"prompt_tokens": 36, "completion_tokens": 22, "total_tokens": 58, "prompt_tokens_details": {"cached_tokens": 0}}}
data: [DONE]
```

The events in their order. [O L58-162; H L1036-1044; LIVE out/c_stream.sse, out/c_tool.sse, out/c_busy.sse] sure

| # | Event | When | Need |
|---|---|---|---|
| 0 | nothing | Until the request is checked and its prompt tokens are counted, no byte is sent: errors up to here are plain HTTP errors (2.10). Exception: a stream that waited over 10 s for the model to load (2.4) [FC 4]. | REQUIRED (Cline tells a too-long prompt by the HTTP 400: 2.10) |
| 1 | role chunk: delta `{"role": "assistant", "content": ""}`, `finish_reason` null | First byte 2.6 ms after the request with a 36-token prompt, 11.3 ms with 224 tokens and a tool (curl's time to first byte). [O L99] | OPTIONAL (Cline allows `role` to be `assistant` or empty: CL @2473500) |
| 2 | comment line `: keep-alive` | One for each progress step of the engine while the prompt is read (8 within 122 ms here), and every 10 s while a request waits or nothing else is sent. [O L112-116; H L1039-1040; S L69-70] | REQUIRED to be tolerated by every reader, which all do (ST L618; OA L412; SSE rule for Cline, likely). Sending them is OPTIONAL but keeps long reads and queue waits from looking dead |
| 3 | progress chunk: delta `{"role": "assistant", "content": null}` plus top-level `prompt_progress` with `total`, `cache`, `processed`, `time_ms` | Only with `return_progress` true, while the prompt is read; the last one has `processed` equal to `total`. `processed` counts the cached part too; `time_ms` runs from the start of the read. [O L83-97, L107-115; S L1112-1125] | REQUIRED (speed test: reads `processed`, `time_ms`, `cache`: ST L629-642) |
| 4 | reasoning chunk: delta `{"reasoning_content": "<text>"}` | The thinking text, up to the `</think>` token. None with effort off. Also the sentence the server writes itself when it ends the thinking (2.8). [O L127-128; S L2154-2167] | REQUIRED (Cline: `reasoning_content` or `reasoning`, CL @2471300; dashboard callback: ACT L320; speed test: ST L645) |
| 5 | content chunk: delta `{"content": "<text>"}` | The answer text. [O L129-130] | REQUIRED (all) |
| 6 | tool call chunks | 2.7 | REQUIRED (Cline, OpenCode) |
| 7 | finish chunk: delta `{}`, `finish_reason` `stop`, `length` or `tool_calls`; top-level `usage` (the counts, or `null` when the usage chunk follows) and `timings` | Once, after the last text. `timings` only when the engine reported its clocks. [O L146-159] | REQUIRED: `finish_reason` (Cline reports "Response stream ended without a finish reason." without one: CL @2471897); `timings` (speed test: 2.13) |
| 8 | usage chunk: `"choices": []`, `"usage": {...}` | Only with `stream_options.include_usage` true. [O L160-162] | REQUIRED (Cline; LiteLLM, which asks for it itself). `choices` must be there as an empty list: Cline's schema demands the field in every chunk that is not an error (CL @2473500) |
| 9 | `data: [DONE]`, then the connection closes | Always last. [H L1044] | REQUIRED (speed test stops reading here: ST L620; OpenAI SDK: OA L72) |

- One chunk per token: the 220-token stream had 220 content chunks, 222 bytes a token on the wire. `</think>` and the
  end token are counted in `completion_tokens` but make no chunk: 11 reasoning + 9 content chunks, 22 tokens.
  [LIVE out/c_busy.sse, out/c_stream.sse; counted with scratch `sse_count.py`] sure
- Without `include_usage` the finish chunk itself carries the counts in `usage`, and no usage chunk follows.
  [O L156-162] source (the speed test runs this way)
- The kinds of chunk do not always come in the order of the table. A call the model writes inside its thinking is
  sent as a call, and the thinking it goes on with as reasoning again: reasoning chunks can follow tool call chunks,
  and content can follow both. [Q4 L94-97] source [FC 11]
- Tokens the server writes itself are in the stream and in the counts like generated ones (`completion_tokens`,
  `predicted_n`): the sentence and the `</think>` with which it ends thinking that reached its limit (2.8), and the
  opening of a forced call in a request that thinks (`tool_choice`, 2.4; without thinking that opening is the end
  of the prompt). [S L1700-1704, L2154-2167, L2271, L2311] source [FC 2]
- An error after the stream began cannot change the HTTP status any more: Basalt writes
  `data: {"error": {"type": "server_error", "message": "..."}}` and then `data: [DONE]`. REQUIRED in this form: the
  speed test reads `error.message` of a chunk (ST L622), Cline takes a chunk with a top-level `error` whose `message`
  is a string as a failure (CL @2470300, schema near @2473900), the OpenAI SDK raises on it (OA L96, L217).
  [H L417-427, L1048-1053] source
  `finish_reason` is `stop` also for a request that was cancelled or whose engine failed: only the token cap and a
  full context give `length`. [O L52-55] source
- What Cline's reader takes from a chunk: `usage` from any chunk; of `choices[0]`: `finish_reason` and `delta`
  with `content`, `reasoning_content` or `reasoning`, and `tool_calls[]`. Unknown top-level fields such as
  `timings` and `prompt_progress` pass. [CL @2469100-2472800] source
- What the dashboard callback takes: `usage.prompt_tokens`, `usage.completion_tokens`,
  `usage.prompt_tokens_details.cached_tokens`, `delta.reasoning_content`, `delta.content`,
  `delta.tool_calls[].function.name` and `.arguments`, `finish_reason`; it counts one token for every chunk that
  carries text. [ACT L303-349] source

### 2.7 Tool calls

What the model writes. A call is plain text between two control tokens, one parameter after the other
(shape as in the prompt of 2.9):

- `<tool_call>` (token 248058) and `</tool_call>` (248059) open and close a call; `</think>` (248069) ends the
  thinking. They count only as these token ids. The same characters arriving as ordinary text tokens are text.
  [Q4 L96; ENC L747-758; LIVE out/tok_ctrl.json, out/tok_plain.json] sure
- Inside: a line `<function=NAME>`, then for each parameter a line `<parameter=KEY>`, the value, a line
  `</parameter>`, at the end a line `</function>`. The value is what stands between the newline after the opening
  line and the newline before the closing line. [ENC L461-477, L715-735]
- A value that parses as JSON is that JSON value, anything else a string; Basalt lets the tool's schema decide, so a
  parameter declared as string stays text. A call that cannot be read is given to the client as answer text.
  [ENC L727-735; F from L1466] source

What the client gets (LIVE req/c_tool.json: one tool `add` with integers `a`, `b` and string `note`; 51 generated
tokens became 15 tool chunks):

```
data: {"id": "chatcmpl-06589cda68934825b966eaae", "object": "chat.completion.chunk", "created": 1796673838, "model": "qwen4-basalt-nvfp4", "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null}]}
: keep-alive
   (4 more comment events)
data: {E, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_8e75f26ac0d84d929d08960e", "type": "function", "function": {"name": "add", "arguments": ""}}]}, "finish_reason": null}]}
data: {E, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "{"}}]}, "finish_reason": null}]}
data: {E, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "\"a\":"}}]}, "finish_reason": null}]}
data: {E, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "2"}}]}, "finish_reason": null}]}
data: {E, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": ",\"b\":"}}]}, "finish_reason": null}]}
data: {E, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "3"}}]}, "finish_reason": null}]}
data: {E, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": ",\"note\":"}}]}, "finish_reason": null}]}
data: {E, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "\""}}]}, "finish_reason": null}]}
data: {E, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "two"}}]}, "finish_reason": null}]}
data: {E, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": " \\\""}}]}, "finish_reason": null}]}
data: {E, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "plus"}}]}, "finish_reason": null}]}
data: {E, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "\\\""}}]}, "finish_reason": null}]}
data: {E, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": " three"}}]}, "finish_reason": null}]}
data: {E, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "\""}}]}, "finish_reason": null}]}
data: {E, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "}"}}]}, "finish_reason": null}]}
data: {E, "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}], "usage": null, "timings": {"cache_n": 0, "prompt_n": 224, "prompt_ms": 182.9, "prompt_per_token_ms": 0.817, "prompt_per_second": 1224.7, "predicted_n": 51, "predicted_ms": 327.6, "predicted_per_token_ms": 6.424, "predicted_per_second": 155.7, "draft_n": 46, "draft_n_accepted": 37}}
data: {E, "choices": [], "usage": {"prompt_tokens": 224, "completion_tokens": 51, "total_tokens": 275, "prompt_tokens_details": {"cached_tokens": 0}}}
data: [DONE]
```

- Start chunk: `index` (0 for the first call of the answer), `id` (`call_` plus 24 hex digits), `type`, the name,
  empty arguments. [O L131-135]
- Argument chunks: only `index` and a piece of the arguments. The pieces joined are JSON without spaces between
  the parameters, here `{"a":2,"b":3,"note":"two \"plus\" three"}`: an opening brace, each key, a non-string value
  in one piece, a string value piece by piece as the model writes it and already JSON-escaped, a closing brace.
  [O L136-137; F from L1466; LIVE out/monitor_tool.json field `tool_calls`] sure
  Two details from the source [FC 5]: a non-string value that is a list or an object is written in Python's style,
  with a space after its commas and colons (`"ids":[1, 2]`); and letters outside ASCII are kept in such a value but
  written as `\uXXXX` in the pieces of a string value. Both are valid JSON. [F L1624, L1647, L1659, L1692] source
- A call that was not sent piece by piece comes as one chunk with `index`, `id`, name and the whole arguments.
  [O L140-144] source
- `finish_reason` is `tool_calls` when at least one call was made, every call is complete and the model stopped by
  itself; a call cut off by the token cap ends with `length`. [O L146-150] sure for the first case
- Need: REQUIRED (Cline, OpenCode). Cline's reader holds back the pieces of a call until its name has come, then
  passes them on one by one; a `function` object must be in every `tool_calls` entry; `index` tells calls apart.
  [CL @2469300-2470100, schema @2473500] source. llmtop shows the main argument of a running call from the
  monitor's copy of the pieces (TOP L524-542), so pieces should keep coming while the model writes.
- Without streaming the same calls are in `message.tool_calls`, their arguments in the spaced style of 2.5. [FC 5]

### 2.8 reasoning_effort and the prompt

The effort changes two places of the prompt: the sentence in the first system turn and the end of the prompt.
Each row was rendered with `POST /apply-template` (LIVE out/tmpl_*.json, out/t_*.json). sure

| The request says | Sentence in the first system turn | The prompt ends with |
|---|---|---|
| nothing about thinking | `Reasoning effort is set to high.` | the assistant header, then `<think>` |
| `reasoning_effort` `off` | `Reasoning effort is set to off.` | the assistant header, then `<think></think>` |
| `reasoning_effort` `low` | `Reasoning effort is set to low.` | `<think>` |
| `reasoning_effort` `high` | `Reasoning effort is set to high.` | `<think>` |
| `reasoning_effort` `xhigh` | `Reasoning effort is set to xhigh.` | `<think>` |
| `reasoning_effort` `none` or `minimal` | as `off` | as `off` |
| `reasoning_effort` `medium` | as `high` | `<think>` |
| `reasoning_effort` `max` | as `xhigh` | `<think>` |
| `enable_thinking` false, or `chat_template_kwargs.enable_thinking` false, or `reasoning.enabled` false | as `off` | as `off` |
| `reasoning` = `{"enabled": true, "effort": "high"}` | as `high` | `<think>` |
| an off switch together with an effort (`enable_thinking` false and `reasoning_effort` `high`) | as `off`: the off switch wins | as `off` |
| `reasoning_effort` `banana` | HTTP 400, `unknown reasoning effort 'banana': use none, low, medium, high or max` | - |

- Need: `off`, `low`, `high`, `xhigh` and no field at all are REQUIRED (OpenCode: OC L31-34; speed test: ST L16,
  L475). `chat_template_kwargs.enable_thinking` false is REQUIRED (speed test: ST L476).
- Need, Cline, from its code [FC 10]: with an effort chosen it sends that word as `reasoning_effort` (today
  `high`); with thinking switched on and no effort chosen it sends `medium`; `minimal` becomes `low`, and `xhigh`
  or `max` become `high` before sending, because the model entry declares no reasoning options. So `low`, `medium`
  and `high` are REQUIRED (Cline). With thinking switched off Cline sends `none` only for a model whose entry lists
  the capability `reasoning`. This entry lists `streaming`, `tools`, `images`: Cline then sends no field at all, and
  Basalt thinks at its default, `high`. So switching thinking off in Cline does not switch it off in the model
  today; `none` becomes REQUIRED (Cline) once the entry lists `reasoning`. The rest is OPTIONAL.
  [CL @7513900, @7518900, @10828580; CS] source; the wire was not seen (question 1)
- The order when several fields are set: any off switch wins; else `chat_template_kwargs.reasoning_effort`, else
  `reasoning_effort` or `reasoning.effort`, else the level a `reasoning_budget` stands for (up to 2048 tokens low,
  more is high, negative is xhigh, 0 is off). More words Basalt takes: `disabled`, `false`, `no_think` (off),
  `maximum` (xhigh). A number from 1 to 100 in place of the word is the same 400 as an unknown word.
  [F L111-152, L718-742; S L1322-1334; Q4 L129-133] source
- The official encoder knows only `xhigh`, `high`, `low`, `off`, uses `high` when nothing is said, and refuses an
  off switch together with an effort. Basalt is more tolerant there (table). [ENC L123-150, L171-197; TPL L94-113]
- With thinking on, the model continues after `<think>`: thinking text, the `</think>` token, then the answer. It may
  write `</think>` at once. With `off` the empty think block is part of the prompt, the first generated token is
  answer text, and the answer has no `reasoning_content`. [ENC L309-317; LIVE out/c_stream.sse,
  out/c_nonstream.json] sure
- `max_tokens` covers thinking and answer together, and Basalt keeps a part of it for the answer. This is on by
  default (`--answer-room auto`; the running server was started without that flag) and needs no field of the
  request, so it applies to every thinking request of the four clients. [FC 2] All of it is source, not exercised.
  - The rule: with a cap of 32 tokens or more, `reserve = min(max(512, cap // 4), cap // 2)` tokens are kept for
    the answer, and the thinking may use `cap - reserve - 16` tokens (16 is the length of the wrap-up below; a
    cap of exactly 32 has no room for it: its thinking gets 16 tokens and is closed with a bare `</think>`). For
    the speed test's think tests (cap 6144) that is 4,592 thinking tokens; for a cap of 32768 (OpenCode's output
    limit, Cline's `maxTokens`) 24,560. Without a cap, the cap is the room the context leaves, so the limit is
    about three quarters of that room. A request opts out with a thinking budget of 0 or less
    (`reasoning_budget_tokens`, `thinking_budget_tokens` or `reasoning_budget`; a `reasoning_budget` of 0 also turns
    thinking off); a positive budget below the limit replaces it. [S L62-66, L321-342, L356-397; CFG L738-741]
  - At the limit the server stops the engine and writes the wrap-up itself: a blank line, the sentence "I have
    thought about this long enough; time to give my answer." and `</think>`, 16 tokens. The sentence goes to the
    client as `reasoning_content`. Then the engine goes on from there and the answer follows in the same stream.
    Such a request ran in two engine passes; their tokens and decode times are added up in `timings`.
    [S L1845-1853, L1990-2005, L2054-2060, L2107-2131, L2154-2167; Q4 L114; LIVE verify/out/tk_wrap.json for the 16]
  - Two more cases end the thinking from the server's side, each with a bare `</think>` and another pass: the model
    writes its end token while it still thinks, and one token comes 256 times in a row inside the thinking
    (`--thinking-loop-tokens`, default 256). [S L1938-1941, L1971-1973, L2093-2106; CFG L726-728]
  - Need: no client asks for any of this, so for compatibility it is OPTIONAL. But it decides what a long thinking
    request returns (an answer, where there would be `finish_reason` `length` and no answer), so the think tests of
    the speed test compare like with like only if our server does the same (question 10).

### 2.9 The prompt the server must build

The prompt of LIVE req/tmpl_tools.json, as `POST /apply-template` returned it (effort `low`, one tool, a system
message, an earlier call with its result). It ends right after `<think>`, without a newline:

```
<|im_start|>system
Reasoning effort is set to low.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "add", "description": "Add two integers.", "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}, "note": {"type": "string"}}, "required": ["a", "b"]}}}
</tools>

If you choose to call a function, use exactly this format:
<tool_call>
<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>system
You are a test helper.<|im_end|>
<|im_start|>user
What is 2+3?<|im_end|>
<|im_start|>assistant
<think>Use the tool.</think><tool_call>
<function=add>
<parameter=a>
2
</parameter>
<parameter=b>
3
</parameter>
<parameter=note>
sum
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>tool
5
<|im_end|>
<|im_start|>user
Thanks. Now 4+5?<|im_end|>
<|im_start|>assistant
<think>
```

The rules behind it. Each was seen in a rendered prompt (LIVE out/tmpl_tools.json, out/t_latesys.json,
out/t_args.json) and has its place in the checkpoint's encoder. sure, unless marked

1. The first turn is a system turn the server writes: the effort sentence. With tools, an empty line and the tools
   block follow in the same turn. [ENC L275-287, L369-380]
2. The tools block is fixed text around one line per tool. The line is the tool object as JSON in Python's default
   style: `", "` between items, `": "` after a key, letters outside ASCII kept, keys in the order the client sent.
   [ENC L635-664] Basalt also rearranges the tools, because one swapped tool moves every later token. It
   remembers the last 64 orders of tool names it has seen, for all clients together and only in memory, and puts a
   request's tools into the remembered order that shares the most names with it, if that is at least half of the
   request's names: the tools that order knows keep its order, the others follow as sent. One tool alone, or a
   list with a name twice, stays as sent. So the same body can render differently after other requests, and
   `POST /apply-template` reads and updates the same memory (I3). OPTIONAL: no client needs it; it saves a full
   re-read when a client shuffles its tools. [F L578-613, L637, L717; H L1494] source [FC 11]
3. A system or developer message stays a system turn only as the first message of the list (position 0); it then
   follows the server's turn as a system turn of its own. At any later position Basalt makes it a user turn, also
   when it is the only system message of the conversation (one that comes after a user message, for example).
   The official encoder would keep every one as a system turn: here Basalt differs on purpose, and we have to
   choose (question 9). [F L557-560, L685-686, L744; ENC L289-296; LIVE out/t_latesys.json for a second system
   message; a first one at a later position: source] [FC 6]
4. A user turn is the header line `<|im_start|>user`, the text, `<|im_end|>` and a newline. Text parts are joined
   with nothing between them (each is tokenized on its own, rule 9). [ENC L382-385, L683-696]
5. An earlier assistant turn always has exactly one think block: `<think>`, the thinking with outer whitespace
   removed, `</think>`; empty when the client sent no thinking. Then the answer text with outer whitespace removed,
   then the calls, then `<|im_end|>` and a newline. [ENC L393-448]
6. An earlier call is written as in the block above. A string argument is written as it is (a newline in it is a
   real newline); every other value as Python-style JSON. Rendered here: the list `[1,2,{"k":"v"}]` as
   `[1, 2, {"k": "v"}]`, `1.50` as `1.5`, `1e5` as `100000.0`, `-0` as `0`, `true`, `null`. [ENC L461-477, L602-606]
   Arguments that are not valid JSON: Basalt writes one parameter named `arguments` with the raw text; the official
   encoder would write a parameter with an empty name. [LIVE out/t_latesys.json; ENC L579-584]
7. A tool result is the header line `<|im_start|>tool`, the text, a newline, `<|im_end|>` and a newline. Results
   that follow one assistant turn are put into the order of its calls, matched by `tool_call_id`. Basalt does this
   itself and only for a complete run: as many results as calls, every id a non-empty string, no id twice, the same
   ids on both sides; otherwise the results stay as sent. (The official encoder would also reorder a run that
   answers only some of the calls; Basalt hands it no ids, so Basalt's rule decides.)
   [F L640-661, L689, L711; ENC L387-391, L507-557] order: source
8. The prompt ends with the header line `<|im_start|>assistant` and `<think>`, plus `</think>` with effort off.
   [ENC L309-317]
9. The prompt is tokenized segment by segment, never as one string. [FC 1] The encoder does not build a string
   but a list of segments of two kinds: scaffolding (the fixed text, in which control tokens are recognised) and
   data (text from the client, tokenized as plain text, so a message that contains the characters `<|im_end|>`
   stays text). Each segment is tokenized on its own and the ids are joined: no token reaches across the border
   between two segments. Basalt does the same: it gives the engine the joined text, the spans that are data and
   the offsets of all borders. [ENC L1-12, L324-329, L353-367; Q4 L35-58; S L1299-1307, L1418-1435; P L33-39,
   L91-95] source; the plain tokenizing of control-token text is LIVE out/tok_plain.json
   The segments in their order (S = scaffolding, D = data; an empty segment is left out):
   - system turn: S `<|im_start|>system` + newline; D the content (one D for each text part). With tools: S two
     newlines (only after a content that is not empty); S the fixed lines from `# Tools` down to `<tools>` +
     newline; for each tool D its JSON line, then S a newline; S `</tools>`, an empty line and the line "If you
     choose to call a function, use exactly this format:" + newline; S `<tool_call>` + newline; D the five example
     lines from `<function={function-name}>` to `</function>` + newline; S `</tool_call>`. At the end S
     `<|im_end|>` + newline. [ENC L369-380, L635-664]
   - user turn: S `<|im_start|>user` + newline; D the content (one D for each text part; an image or video part is
     an S marker); S `<|im_end|>` + newline. [ENC L382-385, L683-712]
   - tool turn: S `<|im_start|>tool` + newline; D the content; S newline + `<|im_end|>` + newline. [ENC L387-391]
   - assistant turn: S `<|im_start|>assistant` + newline; S `<think>`; D the thinking; S `</think>`; D the answer
     text; for each call S `<tool_call>` + newline, D the whole body from `<function=` to `</function>` + newline
     as ONE segment, S `</tool_call>`; then S `<|im_end|>`; S a newline. [ENC L393-477]
   - the end of the prompt: S `<|im_start|>assistant` + newline; S `<think>`; with effort off S `</think>`.
     [ENC L309-317]

   Where it shows: at a border with plain text on both sides. Measured here without the GPU: the tool result `ok`
   + newline. Tokenized as one string with its turn it gives `ok` 547 and ONE token, 271, for the two newlines; by
   segments it gives 547 and 198 (the data), then 198 (the first character of the scaffolding). Basalt's own count
   of that prompt is 65 tokens, the same text tokenized whole has 64. A tool result that ends in a newline is the
   common case (the output of a command). The same happens where a content begins with a newline, and between two
   text parts. In the short prompts of this file both ways give the same ids.
   [LIVE verify/out/ct_nl.json, ct_plain.json, at_nl.json, tk_at_nl.json, tk_h.json, tk_i.json, tk_flat.json]

The first tokens (LIVE out/tok_*.json, `POST /tokenize` with `parse_special` true): `<|im_start|>` 248045, `system`
8678, newline 198, six tokens for "Reasoning effort is set to" (24342, 286, 4879, 369, 716, 310), then the effort
word: `off` 974, `low` 3238, `high` 1496, `xhigh` 830 and 11553. So two efforts share 9 tokens. More ids:
`<|im_end|>` 248046, `<|endoftext|>` 248044, `<think>` 248068, `</think>` 248069, `user` 846, `assistant` 74455.
The whole effort turn has 13 tokens (14 with `xhigh`): the 9, the effort word, `.` 13, 248046 and 198; a single
newline is 198, two newlines are one token, 271. This is the `cached_tokens` 13 that a request of another
conversation got (LIVE out/e_nomodel.json).
Generation ends at 248046 or 248044. [GEN; LIVE metrics.json field `engine.eos_ids`]

What this means for reuse between requests:

- A request with another effort shares 9 tokens with the cached conversation; a request with another tool list, or
  with none, shares at most the effort sentence. llmtop's own notes describe such requests: "A request without tools
  that asks for a summary or a title (a client compacting the conversation, or naming it)". [TOP L569-571]
  `tool_choice` `none` has the same effect: it takes the tools out of the prompt (2.4). [F L1019-1021; FC 11]
- Thinking that a client sends back under the name `reasoning` is dropped (2.4), so that turn is rendered with an
  empty think block and no longer equals what the model wrote. [F L690-695; FC 7]
- The model's own answer comes back re-rendered (rule 5 trims it, rule 9 cuts it into segments), and the model
  need not have written it in the tokens the tokenizer gives for the same bytes. Basalt's engine covers this case:
  where a kept conversation holds ids that spell exactly the bytes of the prompt's next tokens, it goes on from
  the kept ids instead of reading the answer again. Without such a step the cache ends inside the answer of the
  last turn. How often real sessions need it was not measured (I1, number b).
  [BE request_restore.cpp L17-57] source [FC 11]
- Between two turns of one conversation the old part stays equal only if the client sends back what the model wrote:
  the thinking as `reasoning_content` and the calls with unchanged values. Cline's SDK sends `reasoning_content`
  when its history holds thinking, and writes the arguments anew from the parsed values (CL @2459000); rule 6 then
  renders them in one fixed style, so numbers and strings come out as the model wrote them. Whether real sessions
  keep the prefix is not measured (question 2). likely

### 2.10 Errors

Every error body is `{"error": {...}}` with at least `message`; most have `type` too. Recorded (LIVE out/e_*.json,
out/t_bad.json), each answered within 3 ms unless noted: sure

| Case | HTTP | Body |
|---|---|---|
| the body is not JSON | 400 | `{"error": {"type": "invalid_request_error", "message": "Expecting ',' delimiter: line 1 column 79 (char 78)"}}` |
| JSON, but not an object | 400 | `{"error": {"type": "invalid_request_error", "message": "send a JSON object"}}` |
| unknown effort, also with `stream` true | 400 | `{"error": {"type": "invalid_request_error", "message": "unknown reasoning effort 'banana': use none, low, medium, high or max"}}` |
| `n` is 2 | 400 | `{"error": {"type": "invalid_request_error", "message": "n: only 1 choice per request, not 2"}}` |
| prompt + `max_tokens` do not fit (13 ms) | 400 | `{"error": {"type": "invalid_request_error", "message": "request exceeds the context window: prompt (25 tokens) + max tokens (600000) exceeds the context (524288); requests are never truncated. Send a smaller max_tokens (at most 524255 here), or ..."}}` |
| GET on a POST route | 405, header `Allow: POST` | `{"error": {"type": "invalid_request_error", "message": "/v1/chat/completions answers a POST, not a GET"}}` |
| unknown path (a GET; a POST outside `/v1/`) | 404 | `{"error": {"message": "not found"}}` |
| unknown POST under `/v1/` | 404 | `{"error": {"type": "invalid_request_error", "param": null, "code": "unknown_url", "message": "Invalid URL (POST /v1/nope)"}}` |
| unknown monitor id | 404 | `{"error": {"message": "request not found"}}` |

From the source only:

| Case | HTTP | Body |
|---|---|---|
| wrong or missing key, when one is set | 401 | `{"error": {"type": "authentication_error", "message": "missing or wrong API key"}}` [H L452-460] |
| blank model name, or one that is not a string | 404 | type `invalid_request_error`, `param` `model`, `code` `model_not_found`; with several models configured a missing name gets the same with the message "model is required" [H L776-783, L976-987; R L165-174] |
| an OpenAI family Basalt does not serve, such as `/v1/embeddings` (GET or POST) | 501 | type `unsupported`, code `unsupported_endpoint` [H L58-63, L609-614, L999-1004] |
| a role the encoder does not know; `reasoning_content` that is not a string; a tool or a call without a name; a bad `tool_choice`; `max_tokens` that is not a whole number [FC 11] | 400 | type `invalid_request_error`, with the check's own sentence as the message [F L616-637, L664-701, L987-1034; H L119-132; ENC L226-229] |
| without a key: a `Host` that is not allowed, or a POST from a web page whose `Origin` is not allowed [FC 11] | 403 | type `forbidden` [H L203-217, L300-313] |
| without a key: a POST with an `Origin` header that is not `application/json` [FC 11] | 415 | `{"error": {"message": "send application/json"}}` [H L314-316] |
| the engine failed before the answer began | 500 | `{"error": {"type": "server_error", "message": "..."}}` [H L822-826] |
| the model is busy with something that cannot be shared | 409 | type `model_busy` [H L838-839] |
| the server is starting, the GPU is busy, the engine died | 503, `Retry-After` while starting | type `server_error` [H L431, L840-847] |
| body too large, stalled, or cut short | 413, 408, 400 | type `invalid_request_error` [H L279-294, L827-832] |
| a prompt that leaves no room at all | 400 | message starts "request exceeds the context window: prompt (N tokens) leaves no room to answer" [P L16-19] |
| failure after the stream began; also an error of the request itself when the stream had waited over 10 s for the model (2.4) | 200 | an error chunk, then `[DONE]` (2.6) |

- **Not refused: a body without `messages`.** `{"model": "qwen4-basalt-nvfp4"}` was accepted. The prompt was the 17
  tokens of the effort turn and the assistant header; Basalt wrote 4,110 thinking tokens in 30 s until curl gave up,
  and recorded the request as `completed` with HTTP 200. Our server should answer 400 for a missing or empty list.
  [LIVE out/monitor_nomessages.json; req/e_nomessages.json] sure
  An empty body is the same request: Basalt reads it as `{}`. [H L654] source [FC 11]
- Need, all clients: a status outside 2xx and a string in `error.message`. The speed test shows that string
  (ST L609-612); Cline's error schema wants `error.message` as a string, with `type`, `param`, `code` optional (read
  at CL @2464500, source).
- Need, Cline: it recognises a prompt that is too long by the code `context_length_exceeded` or by words in the
  message such as "context window", "maximum context", "too many tokens", "prompt is too long", on status 400, 413
  or 422. Basalt's text has "context window". REQUIRED (Cline) to keep that wording or the code.
  [CL @10827455] source. It tries again on 408, 409, 425, 429, 500, 502, 503, 504, 529 and takes 401 and 403 as a
  key problem (same place, source).
- Need, llmtop: any 4xx on `/api/monitor` means "this server has no monitor" and is asked again only after 30 s; a
  400 on `/slots` means "a llama.cpp router". So `/slots` must never answer 400. [TOP L353-355, L652-654] sure

### 2.11 Status routes

**GET /health** - REQUIRED (start-controller.ps1 wants `status` equal to `ok`: CTL L190). Other fields OPTIONAL.
While starting Basalt answers 503 with `"status": "starting"` and `Retry-After` (H L558-567, source). It is the one
status route that never asks for the key; `/props`, `/slots`, `/metrics`, `/v1/models` and `/api/monitor` do when
one is set (H L504-514, L585-597, source). LIVE health.json:

```json
{"status": "ok", "max_context": 524288, "model": "qwen4-basalt-nvfp4", "images": true, "api_key": false, "loaded": true, "loading": false, "service": "basalt", "percent": null, "swap": null}
```

**GET /props** - REQUIRED (llmtop, speed test). LIVE props.json:

```json
{"default_generation_settings": {"n_ctx": 524288, "params": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "n_predict": -1}}, "total_slots": 64, "model_alias": "qwen4-basalt-nvfp4", "chat_template": "qwen4 encoder (serve/models/qwen4_encoding.py)", "modalities": {"vision": true, "video": true}, "models_autoload": true, "is_sleeping": false, "chat_template_caps": {"supports_tool_calls": true, "supports_parallel_tool_calls": true, "supports_reasoning_effort": true, "supports_system_role": true, "supports_preserve_reasoning": true}, "model_path": "<models>\\Qwen4-35B-A3B-Basalt\\Qwen4-35B-A3B-NVFP4-DFlash2.basalt", "build_info": "basalt 0.7.1", "basalt": {"version": "0.7.1", "capabilities": ["answer_now", "logprobs", "documents", "video"]}}
```

| Field | Who reads it | Need |
|---|---|---|
| `build_info` | llmtop: only when it starts with `basalt` does it read `/metrics` and call the engine "basalt" (TOP L350-351, L1177, L1704); it shows the text as the version (L1170-1171). Speed test: shows it (ST L428, L975) | REQUIRED (llmtop, see question 3) |
| `model_alias` | the model's name in llmtop (TOP L1043, L1197) and in the speed test (ST L439) | REQUIRED (both) |
| `model_path` | file name used when there is no alias (TOP L1198; ST L439) | OPTIONAL |
| `total_slots` | speed test: how many requests run at once; it warns when a test opens more streams (ST L443, L1537-1538) | REQUIRED (speed test) |
| `role` | must not be `router`, or the speed test treats the server as a llama.cpp router (ST L429) | REQUIRED to leave out |
| all others | Basalt's page and llama.cpp tools | OPTIONAL |

llmtop reads `/props` once, after its first good `/slots`, and again only after a poll failed; so its first round
has no `/metrics` read, and a `build_info` or `model_alias` that changes while llmtop runs is not noticed.
[TOP L350-351, L429-432] sure [FC 3]

**GET /slots** - REQUIRED (llmtop, speed test). A JSON list with one object per slot; 64 objects and 25,974 bytes
on Basalt. An idle row (LIVE slots.json) and a busy one (LIVE out/slots_busy.json, read while one stream ran):

```json
{"id": 0, "n_ctx": 524288, "is_processing": false, "state": "idle", "api": null, "model": null, "tok_s": 0.0, "generated": 0, "max_tokens": null, "prompt_tokens": 0, "prefill_done": 0, "reused": null, "ttft_s": null, "draft_len": null, "ctx_used": 0, "drafts_offered": null, "drafts_accepted": null, "started": null, "path": null, "prompt_ms": null, "accept_pos": null, "accept_hist": null, "hit": null}
{"id": 17, "n_ctx": 524288, "is_processing": true, "state": "decoding", "api": "openai", "model": "qwen4-basalt-nvfp4", "tok_s": 260.0, "generated": 65, "max_tokens": 220, "prompt_tokens": 41, "prefill_done": 41, "reused": 0, "ttft_s": 0.2, "draft_len": 7.22, "ctx_used": 106, "drafts_offered": null, "drafts_accepted": null, "started": 1796673962.3073635, "path": "/v1/chat/completions", "prompt_ms": 141.0, "accept_pos": null, "accept_hist": null, "hit": null}
```

| Field | Meaning, and who reads it | Need |
|---|---|---|
| `id` | slot number (TOP L397, L404) | REQUIRED (llmtop) |
| `is_processing` | a request runs in the slot (TOP L400, L404, L407; ST L441 counts them) | REQUIRED (llmtop, speed test) |
| `n_ctx` | context size (TOP L407) | REQUIRED (llmtop) |
| `generated` | tokens written so far. When this field is not null llmtop reads the row with Basalt's names; else it expects llama.cpp's (`next_token[0].n_decoded`, `n_prompt_tokens_processed`, `n_prompt_tokens_cache`, `n_prompt_tokens`, `id_task`). (TOP L385-396) | REQUIRED (llmtop) |
| `reused` | prompt tokens taken from the cache (TOP L388) | REQUIRED (llmtop) |
| `prompt_tokens` | size of the prompt (TOP L388) | REQUIRED (llmtop) |
| `prefill_done` | how far the prompt is read, as a position in the prompt, so the reused part is counted in; llmtop takes a null as 0 (TOP L386-389) | REQUIRED (llmtop) |
| `started` | when the server began to work on the request: after its checks and any wait for its turn, before the engine gives it a slot; seconds since 1970 with fractions. It names the request: a new value means a new request (TOP L390, L399, L405). llmtop ties a running monitor record to the busy slot whose `started` is nearest to the record's `started_at` and less than 3 s from it (TOP L895-899). The monitor's stamp is taken when the request arrives; here the two were 0.4 ms apart. So the two stamps of one request must stay within 3 s of each other. [S L1780-1789; M L100; FC 11] | REQUIRED (llmtop) |
| `tok_s` | the server's own current writing speed (TOP L403) | REQUIRED (llmtop) |
| `state` (`idle`, `prefill`, `decoding`, `preempted`), `api`, `model`, `max_tokens`, `ttft_s`, `draft_len`, `ctx_used`, `drafts_offered`, `drafts_accepted`, `path`, `prompt_ms`, `accept_pos`, `accept_hist`, `hit` | Basalt's page (S L1026-1110) | OPTIONAL |
| `read_ms` | Nibbler's own (not Basalt's): the engine's ms the prompt has been read for, up to the last step that moved `prefill_done`, `prompt_ms` once read, null for an idle slot. The dashboard and the Nibbler App take the reading speed as the change of `prefill_done - reused` (plus `totals.prompt - totals.reused`) over the change of `read_ms` (plus `totals.prompt_ms`): a prompt read in whole 8,192-token chunks moves `prefill_done` about every 1.4 s, so over the time between 1 s polls it read 0 or 8,000+ tok/s | OPTIONAL |

With more than 8 slots llmtop shows only the busy ones and those that just finished (TOP L1123-1133).

**GET /v1/models** (also `/models`), **GET /v1/models/{id}** - OPTIONAL. LIVE out/models.json: an object with
`"object": "list"` and the same rows under `data` and under `models`; one row (also the answer of the second route):

```json
{"id": "qwen4-basalt-nvfp4", "object": "model", "created": 1796672730, "owned_by": "basalt", "status": {"value": "loaded"}, "asleep": false, "meta": {"n_ctx": 524288}, "architecture": {"input_modalities": ["text", "image", "video"], "output_modalities": ["text"]}}
```

### 2.12 Monitor routes: /metrics and /api/monitor

**GET /metrics** - REQUIRED (llmtop). A JSON object of 31 to 36 KB on Basalt; Prometheus text only when asked with
`?format=prometheus` or an `Accept` header (H L513-555, source; OPTIONAL; llmtop sends no `Accept`, TOP L320-331).
llmtop reads it once a second, before `/slots`, with a 1.5 s limit, and only if the `build_info` it has from
`/props` starts with `basalt` (TOP L348-351), so from its second round on. LIVE out/metrics_after.json, the parts
llmtop reads:

```json
{"requests": [
  {"id": "r_0019", "path": "/v1/chat/completions", "slot": 0, "time": 1796673882.9059274, "duration_s": 0.2, "finish": "length", "prompt_tokens": 26, "reused": 0, "output_tokens": 4, "prompt_ms": 93.8, "decode_tok_s": 69.2, "hit_rate": null, "pcie_share": null, "ssd_share": null, "drafts_offered": 6, "drafts_accepted": 3, "ttft_s": 0.15, "draft_len": 1.33},
  ...
 ],
 "totals": {"since": 1796672730, "requests": 19, "prompt": 1488, "reused": 13, "written": 4569, "prompt_ms": 2132.1000000000004, "decode_ms": 33986.600000000006, "cost_input_per_million": 0, "cost_output_per_million": 0, "cost_cache_write_per_million": 0, "cost_cache_hit_per_million": 0, "cost_usd": 0.0},
 ...}
```

| Field | Meaning, and what llmtop does with it | Need |
|---|---|---|
| `requests[]` | the requests that ended last, newest first, at most 12 (S L76) | REQUIRED (llmtop) |
| `requests[].slot` | the slot it ran in | REQUIRED (llmtop) |
| `requests[].time`, `.duration_s` | start in seconds since 1970, and length. A request that ended at most 5 s ago gives its slot a "done" line (TOP L375-383, L404). Agent requests are often shorter than one poll, so without this they would never be seen | REQUIRED (llmtop) |
| `requests[].output_tokens`, `.decode_tok_s` | shown on that line (TOP L381) | REQUIRED (llmtop) |
| `totals.written`, `totals.prompt`, `totals.reused` | running sums over all finished requests: tokens written, prompt tokens, prompt tokens taken from the cache. llmtop adds the tokens of the running slots and shows the change per second as the two speeds (TOP L412-425) | REQUIRED (llmtop) |
| `totals.since` | start time of the counting, a whole number of seconds; a new value tells llmtop that the server restarted (TOP L420-423). Here it is the server's start, the same number as `created` in `/v1/models`. With a totals file (`--totals-file`, or next to a `--config` file; neither is in use here) Basalt keeps the counts and the first start's time over a restart (S L271-290, L1137; serve/totals.py L21-30, source) | REQUIRED (llmtop) |
| other fields of a request (`id`, `path`, `finish`, `prompt_tokens`, `reused`, `prompt_ms`, `ttft_s`, `draft_len`, ...) and of `totals` | S L2241-2268 | OPTIONAL |
| `engine`, `live`, `best`, `experts_map`, `gaps`, `conversation`, `hardware`, `hardware_static`, `history`, `models`, `swap`, `startup` | Basalt's own page (S L1127-1182; R from L182) | OPTIONAL |

**GET /api/monitor** and **GET /api/monitor?id={id}** - REQUIRED (llmtop's agents view, for a server on this PC:
`127.0.0.1`, `localhost` or `::1`, TOP L720-722). The monitor keeps in memory the last 100 requests to the chat route
(and to Basalt's two other conversation routes).
[M L15, L99-111; H L504-512, L784-785] sure

The list (LIVE out/monitor_after.json), newest first. A row has every field of the record except `input`, `output`,
`reasoning`, `response`, `tools` and `tool_calls` (M L298-300):

```json
{"requests": [
  {"id": "e5544d34f0ea", "path": "/v1/chat/completions", "model": "qwen4-basalt-nvfp4", "started_at": 1796673838.3387165, "finished_at": 1796673838.8988154, "state": "completed", "stream": true, "response_format": null, "input_truncated": false, "output_truncated": false, "reasoning_truncated": false, "response_truncated": false, "tool_calls_truncated": false, "error": null, "http_status": 200, "usage": {"prompt_tokens": 224, "completion_tokens": 51, "total_tokens": 275, "prompt_tokens_details": {"cached_tokens": 0}}, "timings": {"cache_n": 0, "prompt_n": 224, "prompt_ms": 182.9, "prompt_per_token_ms": 0.817, "prompt_per_second": 1224.7, "predicted_n": 51, "predicted_ms": 327.6, "predicted_per_token_ms": 6.424, "predicted_per_second": 155.7, "draft_n": 46, "draft_n_accepted": 37}, "wallclock_s": 0.56, "first_token_s": 0.293},
  ...
], "in_flight": 0, "capacity": 100}
```

One record (LIVE out/monitor_tool.json, the tool call request of 2.7; `input` shortened here):

```json
{
 "id": "e5544d34f0ea",
 "path": "/v1/chat/completions",
 "model": "qwen4-basalt-nvfp4",
 "started_at": 1796673838.3387165,
 "finished_at": 1796673838.8988154,
 "state": "completed",
 "stream": true,
 "response_format": null,
 "input": "{\n  \"model\": \"qwen4-basalt-nvfp4\",\n  \"messages\": [\n    {\n    ... (940 characters in all)",
 "input_truncated": false,
 "output": "",
 "output_truncated": false,
 "reasoning": "",
 "reasoning_truncated": false,
 "response": "",
 "response_truncated": false,
 "tools": [{"name": "add", "description": "Add two integers.", "params": [{"name": "a", "type": "integer", "required": true, "description": ""}, {"name": "b", "type": "integer", "required": true, "description": ""}, {"name": "note", "type": "string", "required": false, "description": ""}]}],
 "tool_calls": [{"id": "call_8e75f26ac0d84d929d08960e", "name": "add", "arguments": "{\"a\":2,\"b\":3,\"note\":\"two \\\"plus\\\" three\"}"}],
 "tool_calls_truncated": false,
 "error": null,
 "http_status": 200,
 "usage": {"prompt_tokens": 224, "completion_tokens": 51, "total_tokens": 275, "prompt_tokens_details": {"cached_tokens": 0}},
 "timings": {"cache_n": 0, "prompt_n": 224, "prompt_ms": 182.9, "prompt_per_token_ms": 0.817, "prompt_per_second": 1224.7, "predicted_n": 51, "predicted_ms": 327.6, "predicted_per_token_ms": 6.424, "predicted_per_second": 155.7, "draft_n": 46, "draft_n_accepted": 37},
 "wallclock_s": 0.56,
 "first_token_s": 0.293
}
```

| Field | Meaning, and what llmtop does with it | Need |
|---|---|---|
| list: `requests[].id` | 12 hex digits; used for the detail read (TOP L659, L666) | REQUIRED (llmtop) |
| list: `requests[].finished_at` | null while the request runs. Old finished records are skipped, unfinished ones are read again every second (TOP L660-666) | REQUIRED (llmtop) |
| `id`, `started_at`, `finished_at` | times in seconds since 1970 with fractions (TOP L568, L585-586) | REQUIRED (llmtop) |
| `state` | `queued`, `generating`, `completed` or `error` (M L100); llmtop only asks whether it is `error` (TOP L624) | REQUIRED (llmtop) |
| `first_token_s` | seconds from the start to the first token, null before it (TOP L587, L641) | REQUIRED (llmtop) |
| `input` | the request body as text, printed again as JSON with an indent of 2, letters outside ASCII kept, cut at 131,072 characters (M L16, L94-97). llmtop does not parse it as JSON; it searches the text (below) | REQUIRED (llmtop) |
| `input_truncated` | true when `input` was cut; then llmtop does not trust the message count (TOP L563, L574-575) | REQUIRED (llmtop) |
| `tools` | the offered tools, shortened; llmtop only looks whether there are any (TOP L571) | REQUIRED (llmtop): a list, empty without tools |
| `usage.prompt_tokens`, `usage.completion_tokens`, `usage.prompt_tokens_details.cached_tokens` | filled when the request is done (TOP L579-583) | REQUIRED (llmtop) |
| `output`, `reasoning` | answer text and thinking so far, growing while the request streams; llmtop shows their ends (TOP L584, L589) | REQUIRED (llmtop) |
| `tool_calls[].name`, `tool_calls[].arguments` | the calls so far; `arguments` is the JSON text as far as it has come (TOP L590-592, L524-542) | REQUIRED (llmtop) |
| `error.message` | set when the request failed, else `error` is null (TOP L588) | REQUIRED (llmtop) |
| `path`, `model`, `stream`, `response_format`, `response`, the `*_truncated` flags, `http_status`, `timings`, `wallclock_s`, `in_flight`, `capacity` | Basalt's page | OPTIONAL |

Three details of the record [FC 11]:

- `model` is the name the request asked for (`some-other-name` in LIVE out/monitor_after.json), not the served
  one; without a name it is the served one. [M L99]
- `started_at` is taken when the request arrives, before any waiting. [M L100; H L784-785]
- A request refused with an HTTP error is in the monitor too: `state` `error`, its `http_status`, and the error's
  text in `error.message`. `response` holds the JSON body of an answer that was not streamed (an error body too)
  and stays empty for a stream. [M L249-271; LIVE out/monitor_after.json has both states]

How llmtop reads `input` (TOP L503-504, L544-551): it looks for a line that is exactly two spaces and
`"messages": [` (or `"input": [`), takes the text up to the next line that is two spaces and `]`, and cuts it into
messages with a pattern that expects every message to begin with a line of four spaces and `{` and to end with a
line of four spaces and `}`. Each piece is then parsed as JSON; it uses `role` and `content` (a string or text parts).
If no system message is among them it looks for a top-level line `"system": "..."`. So the layout below is part of
the contract.
REQUIRED (llmtop). The start of the recorded `input`:

```
{
  "model": "qwen4-basalt-nvfp4",
  "messages": [
    {
      "role": "system",
      "content": "You are a test helper. Use tools when asked."
    },
    {
      "role": "user",
      "content": "Call the add tool with a=2, b=3 and note set to the text: two \"plus\" three"
    }
  ],
  "tools": [
    {
      "type": "function"
  ...
```

- From the messages llmtop takes the system prompt and the first user message to tell conversations apart, and the
  line "Working directory: ..." of the system prompt as the project. [TOP L502, L552-577]
- Limits Basalt keeps: 100 records, 131,072 characters for each of `input`, `output`, `reasoning`, `response` and
  each call's arguments, 128 tools, 64 calls. [M L15-20]
- The reading pattern: the list once a second with a 2 s limit; then one detail read, with a 3 s limit, for every
  record that is new or not finished, so the whole `input` of every running request is fetched again every second;
  after a start at most 20 finished records a second. A 4xx on the list stops the reads for 30 s.
  [TOP L648-667] sure
- `POST /api/monitor/clear` empties it and answers `{"remaining": <count still running>}`. OPTIONAL. [M L326-327]

How llmtop finds the server at all (TOP L706-714, L730-768): it looks for processes named `llama-server` or
`basalt`. For `basalt.exe` the command line must contain ` --serve`, and the listening port is taken from the
PARENT process, because Basalt's Python server owns the port and runs the engine as a child. For `llama-server.exe`
the process's own listening ports are taken. Any other server is shown only when llmtop is started with
`-Llama <port>` or `-Llama host:port`. A single own executable is therefore not found by itself (question 3). sure

### 2.13 What the speed test sends and reads

- It finds the server by port, not by process: `GET /props` on the port given with `-Port` (default 8080) and on
  the ports 8080, 8081 and 8082 (a fixed list in the script, not a parameter), then `GET /slots` to count busy
  slots; both again every 2 s. A server on 8085 is tested with `-Port 8085`. [ST L28, L37, L427-443, L449-459,
  L1981] sure [FC 8]
- The tests: nine write tests without thinking (caps 1536, 3072 or 4096 tokens), three think tests (cap 6144; for
  what Basalt does with that cap see 2.8), three read tests that ask for ONE token after about 4,000, 32,000 and
  128,000 tokens of code, and seven tests with 1, 2, 4, 8, 16, 32 and 64 streams at once (cap 1536). The streams of
  one such test all send the same body, seed included, so they likely write the same text and ask for the same
  experts: the easiest case for a batch (likely; not observed). [ST L395-417] sure for the list [FC 8]
- Its request: `messages` with one user message, `max_tokens`, `seed` 42, `cache_prompt` false, `stream` true,
  `timings_per_token` true, `return_progress` true; `model` only for a router; then either `reasoning_effort`
  (`off`, `low`, `high`, `xhigh`) or, without a chosen effort and for a test that should not think,
  `chat_template_kwargs` `{"enable_thinking": false}`. Never both. No `stream_options`. [ST L463-478] sure
- The reading tests put a new random mark at the very start of the prompt on every run, because "Basalt keeps
  conversations even with cache_prompt false". So nothing but the server's own first turn can be reused, and the
  test measures the bare read speed. [ST L464-466] sure
- From the stream it takes only lines that begin with `data: `. `[DONE]` ends the read. `error.message` in a chunk
  is a failure. From each chunk: `timings`, `prompt_progress` (`processed`, `time_ms`, `cache`), and of
  `choices[0].delta` the `reasoning_content` and `content`. A chunk without `choices` is skipped. [ST L615-662] sure
- The result of a test comes from the last `timings` of each stream: `prompt_n` and `prompt_per_second` (read
  speed) of the first stream; `predicted_n` summed over the streams; `predicted_per_second` (write speed) averaged
  over the streams; `draft_n_accepted` over `draft_n`, each summed (share of accepted draft tokens).
  REQUIRED (speed test). [ST L695-701] sure
- Not from `timings` [FC 8]: for a test with several streams the headline "together" is the summed `predicted_n`
  divided by the seconds of the whole test on the client's clock, from the start of the requests to the end of the
  last stream. Reading the prompts, waiting for a slot and the HTTP work all count in it. [ST L682-683, L702] sure
- While the stream runs: if a chunk has `timings`, the test takes the server's `predicted_n` and `predicted_ms` for
  its moving speed. If only the last chunk has them, as with Basalt, it counts one token for every chunk with text,
  on its own clock. [ST L623-628, L647-661] sure
  The slowest and the fastest second of a test (and the peak it shows) come from the same counts: with Basalt they
  are chunks per second on the client's clock, not server figures. [ST L664-669, L690-694, L704-706] sure [FC 8]
- What the `timings` fields mean in Basalt [FC 9]: `cache_n` reused prompt tokens; `prompt_n` prompt tokens minus
  those; `prompt_ms` the engine's clock for reading them; `prompt_per_token_ms` and `prompt_per_second` follow from
  these two. `predicted_n` is the server's count: generated tokens, the end token, and tokens the server wrote
  itself (2.6). `predicted_ms` is the engine's clock from the start of its decode loop to the end of the request,
  summed over the passes of a request that had several (2.8). `predicted_per_token_ms` and `predicted_per_second`
  do NOT follow from `predicted_n`: they use the engine's own count of decoded tokens. The two counts agree in a
  normal request and differ in one that was cut off: the recorded 4,110-token request has `predicted_ms` 29918.2,
  `predicted_per_token_ms` 7.265 and `predicted_per_second` 137.6, which is 4,118 tokens (4,110 would give 7.279
  and 137.4). `draft_n` and `draft_n_accepted`: the draft tokens offered and accepted, only when the engine reports
  them. Tokenizing, waiting for a slot and the HTTP work are in neither clock.
  [S L2054-2060, L2220-2221, L2638-2653; BE request_prefill.cpp L96, decode_loop.hpp L35, request_finish.cpp L50:
  the path of a request that runs alone; the clocks of several at once (batch_round.cpp) were not read] source;
  LIVE out/monitor_nomessages.json for the two counts
- A non-2xx answer: it shows `error.message` of the body. [ST L609-612]

### 2.14 Routes that help testing (OPTIONAL for the clients)

| Route | Request | Answer (LIVE) |
|---|---|---|
| `POST /apply-template` | the fields of a chat request (`messages`, `tools`, the thinking fields); `model` may be missing | `{"prompt": "<the whole prompt as text>"}`; nothing is generated, no slot is used (H L1491-1499). Not in Basalt's POST-only list, so a GET is a plain 404 |
| `POST /tokenize` | `{"content": "<text>", "parse_special": true or false}` | `{"tokens": [44240, 15131, 13]}` for "Say hi." (H L1470-1479). The text is tokenized as ONE string: a whole prompt sent here does not get the segment borders of the chat path (2.9, rule 9) [FC 1] |
| `POST /v1/messages/count_tokens` | a request in Anthropic's shape (`messages`, `tools`, `system`, `max_tokens`) | `{"input_tokens": 65}`: the token count of the prompt as the chat path makes it, by segments; nothing is generated (H L1499-1504; S L1336-1346). The one route that shows that count without the GPU [FC 1] |
| `POST /detokenize` | `{"tokens": [44240, 15131, 13]}` | `{"content": "Say hi."}` (H L1480-1490) |
| `POST /v1/answer_now` | a request id or session | ends the thinking of a running request so that it answers (H L740-745, source) |

### 2.15 Times measured on Basalt's front end

All LIVE; the times are curl's `time_total` unless noted; the client was on the same machine.

| What | Time | Record |
|---|---|---|
| `POST /apply-template`, a small request | 1.6 to 3.2 ms | out/tmpl_*.json, out/t_*.json |
| `POST /apply-template`, a 209,400-byte body with 202 messages; 207,860 bytes back | 5.3, 3.8, 3.9 ms | req/big_tmpl.json |
| `POST /tokenize`, a 190,073-byte body; 58,058 tokens back in 294,644 bytes | 24.1, 23.1, 46.7 ms | req/big_tok.json |
| `GET /slots` (25,974 bytes), `GET /api/monitor` | 2.2 ms, 2.1 ms | out/slots_after_hang.json |
| a refused chat request | 1.6 to 2.9 ms; the context check 13.1 ms | out/e_*.json |
| first byte of a stream | 2.6 ms with a 36-token prompt, 11.3 ms with 224 tokens and one tool (`time_starttransfer`) | out/c_stream.sse, out/c_tool.sse |

Measured again in the fact check, with other jobs running on the machine: the 209 KB render 20.4, 5.0 and 27.3 ms;
the 190 KB tokenize 29.5, 36.0 and 29.0 ms; a small render 22.8, 2.0 and 14.5 ms. The answers were byte for byte
those of the first recording. So the low figures of the table are the quiet-machine case; under load Basalt's
Python front end scatters by about 25 ms. [LIVE verify/out/big_tmpl.json, big_tok.json, tmpl_tools.json]

Prompt reads, from `timings` (new tokens: `prompt_ms`): 12: 46.0; 17: 62.2; 26: 92.9 and 93.8; 28: 96.4; 36: 122.4;
41: 141.3; 224: 182.9. Up to 41 tokens that is 3.4 to 3.8 ms a token (a straight line: about 7 ms plus 3.3 ms a
token); at 224 tokens 0.82 ms. All without a long cached prefix before them. Why short reads cost this much was
not looked up in Basalt's engine: the words "the pace of writing", which stood here, had no source. [FC 14]

Not measured: the tokenizer time inside a real chat request. There Basalt hands the prompt text to the engine, which
tokenizes it itself (`engine.text_prompt` is 1 in `/metrics`; P L1-5), so the `/tokenize` time above is the Python
front end's tokenizer only.

Writing, from `timings` (tokens: `predicted_ms`, tok/s): 2: 33.2, 60.2; 4: 57.8, 69.2; 16: 204.2, 78.4; 22: 178.8,
123.0; 31: 247.5, 125.3; 51: 327.6, 155.7 (a tool call); 220: 800.4, 274.9 (counting upwards, all 196 drafted
tokens accepted); 4,110: 29,918.2, 137.6 (free thinking). Short answers are slow per token: the first tokens cost
14 to 17 ms each.

## 3. Ideas and hypotheses for our engine

No experiment below was run; each says what to run and which number decides. "GPU" marks those that need the
engine; the others need only CPU code or the Basalt routes of 2.14. The fact check tightened every experiment
[FC 12]: what each one had been missing is said in the last section.

**I1. Keep several conversations cached, and never let a side request push out the main one.**
Why: a title or summary request has no tools and often another effort, so it shares at most the effort sentence,
about ten tokens, with the conversation it belongs to (2.9); if it takes over the only cache, the next turn of the
agent reads everything again.
Experiment (GPU; against Basalt for the reference numbers, then against our engine with 1, 2 and 4 kept
conversations): a script plays 20 turns of one conversation with a tool list of about 3,000 tokens, each turn
adding one call and one tool result of about 300 tokens. It sends back exactly what the server wrote (the thinking
as `reasoning_content`, the calls unchanged), so that the test measures the cache and not the client. After turns
5, 10 and 15 it sends a small request without tools and with effort off. Numbers, for every turn k of the
conversation after the first (the side requests are not turns):
(a) `cached_tokens(k) >= prompt_tokens(k-1)`: the whole earlier prompt was found again. This must hold on every
turn, also on 6, 11 and 16, which follow a side request.
(b) `cached_tokens(k) - prompt_tokens(k-1)` against `completion_tokens(k-1)`: how much of the model's own answer
was found again (0: the answer was read a second time; see 2.9, the item on the model's own answer).
(c) the memory one kept conversation costs, in bytes per token of its prompt.
Decision: the smallest number of kept conversations for which (a) holds on every turn, at the cost (c). Dead if
(a) holds with one kept conversation.

**I2. Read only what is new in a request.**
Why: the body repeats the whole conversation; 2.15 shows 4 to 5 ms for parsing and rendering 209 KB and 23 to 47 ms
for tokenizing 58,058 tokens on Basalt's two routes (more on a busy machine), work that comes before the engine can
start. Keep, per cached conversation, the bytes of each message as received and its tokens; compare the new body
message by message; render and tokenize from the first difference on. Rule 9 of 2.9 makes this exact: every segment
is tokenized on its own, so the ids of a message do not depend on what follows it. What does depend on the whole
body is small and must be compared first: the effort, the tool list and `tool_choice` (they make the first turn),
the position of a system message (rule 3) and the order of a run of tool results (rule 7).
Experiment (CPU only): (a) correctness: for 1,000 pairs made from one body (the body cut after message i, and the
same body cut after a later message j, in a tenth of the pairs with the last message of the shorter one changed)
the incremental path gives exactly the ids of the full path. Number: pairs that differ, 0. (b) speed: the full
body, then the same body with one more message. Number: milliseconds from the last body byte to "token ids ready",
full against incremental, median of 100. Target: under 1 ms incremental. Dead if the full path is already under
2 ms for this body.
Bodies: `req/big_tmpl.json` (202 messages, 61,795 tokens when its prompt is tokenized as one string; it has no
tools, no calls and no tool results) and one real agent session from the `input` of a monitor record, which has
all three.

**I3. Use Basalt's /apply-template as the oracle for the prompt builder.**
Why: fact 3. Experiment (CPU only), in three steps:
(a) Text: for every body of the corpus get the prompt from Basalt's `/apply-template` and from our code and
compare bytes. Number: bodies that differ, 0.
(b) Tokens of one segment: send each segment of our own segment list to `POST /tokenize` on its own (data with
`parse_special` false, scaffolding with true) and compare with our tokenizer's ids for that segment. Number:
segments that differ, 0.
(c) Borders: the token count of the whole prompt, ours against Basalt's. `/tokenize` on the whole prompt is NOT
this oracle: it tokenizes one string and gave 64 where the chat path counts 65 (2.9, rule 9). Use
`POST /v1/messages/count_tokens` with the body rewritten in Anthropic's shape (CPU only), or
`usage.prompt_tokens` of the real chat request with `max_tokens` 1 (GPU). Number: bodies whose count differs, 0.
The corpus: the 19 template bodies in `req/` (`tmpl_*`, `t_*` and `big_tmpl`; `t_bad` must be refused by both
sides); real requests from the `input` of monitor records of Cline and OpenCode sessions (only records with
`input_truncated` false); and one body for each border case: a tool result
that ends in one newline and in two, a content that begins with a newline, a content in several text parts, an
empty content, an assistant turn without thinking and one whose thinking has blank lines around it, call arguments
that are not JSON and arguments that are a JSON list, letters outside ASCII in a tool's description and in an
argument, `tool_choice` `none`, a system message at position 2, a `developer` message, and the text `<|im_end|>`
inside a user message and inside a call argument.
A body with two or more tools can come back from Basalt with its tool lines in another order, taken from its
memory of earlier requests (2.9, rule 2): count a difference that is only this order apart from the real ones.
Decide on purpose in the places where Basalt leaves the official encoder (2.9, rules 2, 3, 6 and 7).

**I4. One event per decode step instead of one per token.**
Why: a decode step with drafts accepts several tokens at once (`draft_len` 7.22 in LIVE out/slots_busy.json, a run
that counted upwards and had every draft accepted; code gives fewer); Basalt still writes and flushes one event of
about 222 bytes per token, and LiteLLM, a Python program, reads and writes each one again (likely the larger cost).
Experiment A (CPU only): a small program replays the content events of `out/c_busy.sse` in a loop (the file holds
220 tokens) at 300, 1,000 and 3,000 tokens a second, with 1, 2, 4 and 7 tokens per event, into the speed test's
reader and into a client behind the LiteLLM proxy. Numbers: CPU seconds of the reader and of the proxy per 10,000
tokens, and the highest rate at which the last event still arrives within 50 ms of being sent.
Experiment B (GPU): four streams at once through the controller, one token per event against one event per decode
step. Numbers: the sum of `timings.predicted_per_second` (does writing events slow the engine?) and the tokens per
second on the client's clock behind the controller (does the proxy fall behind? the server's clock cannot show it).
Decision: join tokens if a number of B improves by more than 2 %, or if A shows a reader that cannot keep up at
600 tok/s. Dead if events per token cost less than 1 % of one core at 600 tok/s on every reader.
Conditions when tokens are joined: (1) every text chunk carries `timings` with the running `predicted_n` and
`predicted_ms` when the request has `timings_per_token` true; else the speed test counts chunks as tokens for its
moving speed and for its slowest and fastest second (2.13), and the dashboard's live token count does the same
(2.6) until the final usage arrives. (2) One event still holds one kind of text: reasoning, content, or the piece
of one call.

**I5. The decode loop hands text to a writer and goes on.**
Why: fact 7; with several requests in one batch a single slow reader would hold all of them. One queue per
connection; if it fills, join the waiting text into one event instead of waiting.
Experiment (GPU): four streams of at least 4,000 tokens each; one client stops reading after the first event and
keeps its connection open. (A reader that only slows down is hidden by the socket buffers for many seconds: at
150 tok/s and 222 bytes an event the server writes about 33 KB a second.) Numbers: `predicted_per_second` of the
other three against a run with four fast readers (within 1 %); the longest gap between two decode steps (under
twice the median); and the memory held for the stalled connection, which must stop growing at a set limit, where
the request is cancelled.

**I6. Read small additions in one pass.**
Why: 2.15: Basalt needs 46 to 183 ms for 12 to 224 new tokens, and an agent turn usually adds a tool result of
some tens to a few thousand tokens. One pass over the weights reads 4.84 GiB at 272 GB/s, 18 to 19 ms [AG].
Experiment (GPU, Basalt first): build a 50,000-token conversation, then send turns that add 16, 64, 256, 1,024 and
4,096 tokens, each size five times with a fresh addition, thinking off and `max_tokens` 1. A run counts only if
`timings.cache_n` is at least the size of the conversation before the addition: else it measured a cache miss.
Number: the median `timings.prompt_ms` for each size. (Basalt's clock starts when its engine takes the request,
before it looks for the kept conversation, and ends when the prompt is read: BE request_restore.cpp L60-66,
request_prefill.cpp L96. Ours must run over the same stretch to be compared.) Target for 256 new tokens: under
40 ms. Dead if Basalt with a warm prefix already reads 256 tokens in under 40 ms: then the slow numbers of 2.15,
all taken with `cache_n` 0 or 13, came from the cold start.

**I7. Refuse before the GPU is touched.**
Why: fact 8. All checks of 2.4 and the context fit need only the parsed body and the token count.
Experiment (CPU only): send the bad bodies of 2.10, plus an empty body, a body without `messages`, one with an
empty list, and one whose `max_tokens` is 600000. Numbers: the HTTP code of each (400, and 404 or 405 for the path
cases); the time from the last body byte to the answer (under 1 ms for the field checks; for the context fit the
tokenizer's time and nothing else); and the count of GPU kernels started for these requests (0).

**I8. Status answers from snapshots.**
Why: fact 10. Publish slot rows, totals and the last finished requests as a ready block the HTTP threads copy;
keep each record's `input` text as it will be sent.
Experiment (GPU): during one long decode, poll `/slots`, `/metrics` and the monitor list 100 times a second each
(100 times llmtop's rate), and as often `/api/monitor?id=` of the running request, whose `input` is at Basalt's
limit of 131,072 characters (llmtop fetches that text again every second). Five runs with polling and five
without, in turns, same prompt and seed. Numbers: the median `predicted_per_second` with polling against without
(within 0.5 %; the test counts only if the five runs without polling lie within 0.25 % of each other), and the
slowest status answer (under 5 ms; llmtop gives up after 1.5, 2 and 3 s).

**I9. Keep the transport as simple as Basalt's.**
Why: HTTP/1.0 with a close after each answer is all four clients need (2.2); it needs no chunked encoding and no
connection reuse. The price is one new connection per request and per poll.
Experiment, part 1 (CPU only): 100 reads of `/health` from our server with curl, once each on a new connection
and once all on one kept connection. Number: the difference in total time per read (expected under 0.3 ms on this
machine; curl's `time_connect` alone shows only the TCP handshake). Part 2 (GPU): through the controller, the time
to the first text chunk of a small streamed request with thinking off, median of 20, with the server answering
HTTP/1.0 and close against HTTP/1.1 and a kept connection: it shows what a new connection costs LiteLLM's Python
client. Connection reuse is worth building only if a part shows more than 1 ms per request.
If HTTP/1.1 is built: every stream must end its body right after `[DONE]` (LiteLLM's reader waits for that end,
2.2), `Expect: 100-continue` must be answered, and each of the four clients must be run against it once.

**I10. Count and time exactly as Basalt does, and also report the wall clock.**
Why: fact 9: most of the speed test's result is whatever `timings` says, the rest is the client's clock. Use
Basalt's meanings (2.13) for the fields the tests read and add our own fields for the time from the last body byte
to the first token.
Experiment (GPU): the speed test's "1 at once" and "4 at once" runs against our server. Numbers:
(a) one stream of 1,536 tokens: our `predicted_per_second` against the client's own rate (the text chunks after
the first, over the time from the first to the last). They must agree within 2 %; else our clock flatters, or the
stream lags behind the engine. (With `predicted_ms` itself the two cannot be compared for short answers: the
server's clock holds the first step, the client's does not.)
(b) four streams: the test's "together" figure (all `predicted_n` over the client's seconds) against the sum of
the four `predicted_per_second`. The gap is the time outside the decode clock (reading the prompts, waiting, HTTP),
and our own fields must account for it.
(c) `usage.completion_tokens` equal to `predicted_n` in every request, counted as in 2.13.
Basalt's figures to compare with: 140 to 154 tok/s for one stream of new code, 335 tok/s together for four [AG].

## 4. Open questions

1. What does Cline really send? From its code (2.4, 2.8): `reasoning_effort` `high` with today's settings,
   `max_tokens`, `stream_options.include_usage`, the tools as `tools`, and no thinking field at all once thinking
   is switched off, because the model entry lacks the capability `reasoning`. No Cline request was in the monitor
   to confirm it. To settle: one Cline request with thinking on and one with thinking off, then
   `GET /api/monitor?id=<id>` and look in `input` for `reasoning_effort`, `max_tokens`, `tools` and the
   `reasoning_content` of the assistant turns. If "off" has to work from Cline, the model entry in Cline's
   `models.json` needs the capability `reasoning`; then Cline sends `none`. [FC 10]
2. Do real Cline and OpenCode sessions keep the prompt prefix equal from turn to turn (thinking sent back, calls
   unchanged, tools in a steady order)? Number to look at: `cached_tokens / prompt_tokens` per turn in the monitor
   records of a real session.
3. llmtop unchanged: it finds only `llama-server.exe` or `basalt.exe --serve` with the port on the parent process,
   and it reads `/metrics` only when `build_info` starts with `basalt` (2.11, 2.12). With an own executable this
   works only through `-Llama 127.0.0.1:<port>` and a `build_info` such as "basalt-compatible ...". Is that label
   acceptable, or may llmtop learn one more name?
4. Port and model name: take over 8085 and `qwen4-basalt-nvfp4`, so that Cline, the controller's `$Extra` line and
   OpenCode need no change, or use new ones and change three configs?
5. Images and video: Cline and OpenCode list image input for this model (CS; OC L28) and Basalt's `/health` says
   `"images": true`. Must the first version read image parts, or is a 400 for them acceptable?
6. Which of Basalt's extras does anybody here use: `response_format` with a JSON schema (one such request, not from
   this test and of unknown sender, was in the monitor: LIVE out/monitor_after.json), `logprobs`, `/v1/responses`,
   `/v1/messages`, `/v1/completions`, `/v1/answer_now`?
7. How many slots should `/props` promise? Basalt says 64 and the speed test opens up to 64 streams (ST L411-417),
   warning when a test opens more than `total_slots`. Fewer slots with a queue would be honest but changes those
   tests.
8. Which errors does LiteLLM retry or punish with its 60 s cooldown when a model has only one server
   (`num_retries: 2`, `allowed_fails: 0`, `cooldown_time: 60`: CTL L99-101)? Partly read [FC 13].
   Cooldown: LiteLLM's Python rules consider only 401, 402, 404, 408, 429 and every status outside 4xx, and for a
   model group with one server and no fallback they then decide against a cooldown when `allowed_fails` is set on
   the router without a policy per kind of error, which is this controller's case.
   [LL router_utils/cooldown_handlers.py L313-327, L511-518, L577-579] source
   Retry: LiteLLM's general rule retries 408, 409, 429 and 5xx [LL utils.py L8536-8562], but the router's own
   decision is taken in its compiled core [LL router_rust/surface/retries.py L246-265], which cannot be read here;
   whether that core also decides the cooldown in this version is not known. UNVERIFIED for both.
   To settle: let a test server on the backend's port answer one request with a 503 and count the requests that
   arrive in the next 60 s.
9. System messages after position 0: follow Basalt (user turns) or the official encoder (system turns)? The first
   keeps Basalt's prompts, the second the checkpoint's own format (2.9, rule 3).
10. The answer room (2.8) [FC 2]: keep Basalt's default (thinking limited to the cap minus a reserve, a wrap-up
   the server writes, the two other closings of the thinking), make it a switch, or leave it out? Without it a
   thinking request that reaches its cap returns no answer; with it some tokens of a thinking answer are the
   server's own, and the think tests of the speed test depend on it.

## Key to the tags

- **Need.** `REQUIRED (client)`: that client breaks, or loses a display, without the item. `OPTIONAL`: Basalt has
  it, none of the four clients is known to use it.
- **Sureness.** `sure`: seen on the wire here and found in the source. `source`: read in the source, not exercised.
  `likely`: inferred. `UNVERIFIED`: remembered only.
- **Sources.** The tags below; `L` numbers are lines of the files as they are on this machine on 2026-12-07.

| Tag | File |
|---|---|
| H | <basalt>-0.7.1/serve/handler.py (routes, errors, the event stream) |
| O | <basalt>-0.7.1/serve/api/openai.py (chat chunks) |
| F | <basalt>-0.7.1/serve/frontend.py (request fields, output parser) |
| S | <basalt>-0.7.1/serve/service.py (slots, metrics, timings) |
| M | <basalt>-0.7.1/serve/monitor.py (request monitor) |
| R | <basalt>-0.7.1/serve/router.py (model lookup) |
| P | <basalt>-0.7.1/serve/prompt.py (context fit) |
| Q4 | <basalt>-0.7.1/serve/models/qwen4.py (Qwen4 dialect) |
| BE | <basalt>-0.7.1/src/program/serve/ (the engine's request clocks; how it finds a kept conversation) |
| EP | <basalt>-0.7.1/serve/engine/process.py (the front end's side of the engine pipe: prompt count, admission to a slot, heartbeats) |
| SEC | <basalt>-0.7.1/serve/security.py (rules for `Host` and `Origin`) |
| CFG | <basalt>-0.7.1/serve/config.py (the server's flags and their defaults) |
| PY | %USERPROFILE%/AppData/Local/Programs/Python/Python313-arm64/Lib/http/server.py (the HTTP server class of Python 3.13 that Basalt builds on) |
| ENC | <models>/RadixArk-Qwen4-35B-A3B-NVFP4/encoding_qwen4.py (the checkpoint's own prompt encoder) |
| TPL | <models>/RadixArk-Qwen4-35B-A3B-NVFP4/tokenizer-compat/chat_template.jinja |
| GEN | <models>/RadixArk-Qwen4-35B-A3B-NVFP4/generation_config.json |
| TOP | <dev>/Video/Dashboard/llmtop.ps1 |
| ST | <dev>/Video/LlamaServer/speed-test.ps1 |
| CTL | <dev>/Video/Controller/start-controller.ps1 |
| ACT | <dev>/Video/Controller/dashboard_activity.py (runs inside LiteLLM) |
| CL | %USERPROFILE%/.vscode/extensions/saoudrizwan.claude-dev-4.1.28/dist/extension.js (Cline 4.1.28, minified; `@N` is a byte offset, found with `grep -o -b -F "<text>"`) |
| CS | %USERPROFILE%/.cline/data/settings/providers.json and models.json (shown with key values masked) |
| OC | %USERPROFILE%/.config/opencode/opencode.jsonc (the key line was not shown) |
| LL | %USERPROFILE%/litellm/venv/Lib/site-packages/litellm/ (LiteLLM 1.111.0) |
| OA | %USERPROFILE%/litellm/venv/Lib/site-packages/openai/_streaming.py (OpenAI SDK 3.59.0, which LiteLLM uses) |
| AG | <dev>/Nibbler/AGENTS.md ("Measured facts") |

**LIVE** = measured here on 2026-12-07 against the running Basalt 0.7.1 at `http://127.0.0.1:8085`, one request at a
time. Request bodies are in `<ref>/scratch/14-api-compat/req/<name>.json`, the answers in
`<ref>/scratch/14-api-compat/out/<name>.*` (the first five status reads lie one folder up). Command:

```
curl.exe -s -m 30 -D out/<name>.headers.txt -o out/<name>.json -H "Content-Type: application/json" --data-binary @req/<name>.json http://127.0.0.1:8085<path>
```

(status routes: a plain GET; streams: with `-N`, saved as `<name>.sse`). Eight requests generated text: 16, 22, 51,
31, 4, 220, 2 and 4,110 tokens. The 4,110-token one was a mistake of this test: a body without `messages` was expected
to be refused, but Basalt answered it and wrote until curl's 30 s limit closed the connection (see 2.10). All other
requests were prompt renders, tokenizer calls, refused requests and status reads, which generate nothing. While the
220-token stream ran, the status routes were read once (2.11).

`LIVE verify/...` names a recording of the fact check: the bodies are in
`<ref>/scratch/14-api-compat-verify/req/`, the answers in `.../14-api-compat-verify/out/`. The fact
check sent only requests that generate nothing (see the next section).

## Verification (fact check)

Done on 2026-12-07 by a second engineer, who did not write sections 1 to 4 and was asked to assume they contain
errors. Each change is marked `[FC n]` where it stands; `n` is the number in the list below.

### What was checked

- **Sources.** Every reference of sections 1 and 2 was opened at its lines and compared with the sentence it
  stands behind: Basalt's front end (H, O, F, S, M, R, P, Q4; EP, SEC, CFG and the engine files under BE were
  added), the checkpoint's encoder, template and generation settings (ENC, TPL, GEN), llmtop and the speed test
  (TOP, ST), the controller and its callback (CTL, ACT), Cline's bundle and settings (CL, CS), OpenCode's config
  (OC), LiteLLM and the OpenAI SDK (LL, OA). No key was read: key values were masked and the key lines skipped.
- **Recordings.** Every file under `<ref>/scratch/14-api-compat/` was compared with the JSON, the
  counts and the numbers quoted from it: the 64 slot rows and 25,974 bytes, the 12 finished requests and the
  totals, the 220, the 11 + 9 and the 15 chunks, the token ids, the times of 2.15. They agree with the text.
- **Basalt's encoder.** Basalt runs its own copy (`serve/models/qwen4_encoding.py`). It was compared with the
  checkpoint's file: the code that builds the segments is the same; the copy only lacks the tokenizer, label and
  parser parts and the training flags. So the ENC lines describe what Basalt renders.
- **Own requests.** 27 to the running Basalt, one at a time: 1 `GET /health`, 17 `POST /tokenize`,
  7 `POST /apply-template`, 2 `POST /v1/messages/count_tokens`. None of them generates text or starts engine work.
  No generating request was sent, because this task was not to use the GPU; what can only be seen with generation
  is listed under "What stays unverified".
- **Found right as written**, among others: the routes of 2.3, the transport headers, the recorded error bodies,
  the effort table of 2.8, prompt rules 1, 5, 6 and 8, the order and the counts of the stream events, the places
  of `usage` and `timings`, the monitor's fields and limits, every field llmtop reads with its line, the speed
  test's stream reader, the token ids.

### What was changed, and the evidence

1. **The prompt is tokenized segment by segment.** Before: rule 9 only said that client text never becomes a
   control token, and fact 3 and I3 took `/apply-template` with `/tokenize` as the oracle for the prompt and its
   tokens. Evidence: the encoder tokenizes each of its segments on its own (ENC L324-329), and Basalt hands the
   engine the data spans and every segment border (Q4 L35-58; S L1336-1346; P L33-39, L91-95). Measured without
   the GPU: one conversation counts 64 prompt tokens with the tool result `ok` and 65 with `ok` + newline
   (`POST /v1/messages/count_tokens`), but the second prompt tokenized as one string has 64: the newline of the
   result and the newline of the scaffolding are one token, 271, there, and 198 and 198 by segments.
   [LIVE verify/out/ct_plain.json, ct_nl.json, at_nl.json, tk_at_nl.json, tk_h.json, tk_i.json]
   Changed: fact 3; `content` in 2.4; rules 4 and 9 of 2.9, with the list of segments; two rows of 2.14; I2; I3.
2. **The answer room is on by default.** Before: 2.8 called the thinking budget and the room kept for the answer
   controls that "none of the four clients sets", OPTIONAL. Evidence: it is no field of the request but the
   server's default (`--answer-room auto`, CFG L738-741; the running server's start line has no such flag), and the
   rule runs for every request that thinks (S L356-397). The wrap-up sentence is in Q4 L114 and has 16 tokens (LIVE
   verify/out/tk_wrap.json); the server's own tokens are streamed and counted (S L2154-2167). Changed: 2.8 (the
   rule, its numbers for the caps 6144 and 32768, the two other closings from the server's side), `max_tokens` in
   2.4, row 4 and a note in 2.6, 2.13, question 10. Read in the source only: seeing it needs a generating request.
3. **llmtop does not read `/props` every second.** Before: fact 10 and 2.1 had `/props` among the routes read once
   a second. Evidence: llmtop asks for `/props` only while it has none, after its first good `/slots`, and a
   failed poll clears it (TOP L429-432); `/metrics` is read only with a `build_info` from that answer (TOP
   L350-351). Changed: fact 10, 2.1, 2.11, 2.12, I8.
4. **"No byte before all checks" has an exception, and two waits were mixed.** Before: 2.2 said that more requests
   than slots wait in a queue and that a waiting stream gets its headers and a comment line every 10 s, with H
   L331-364 as the source; 2.4 and 2.6 knew no exception. Evidence: H L331-364 is the wait for the model's turn in
   Basalt's router, granted at once while the model is loaded and nothing is swapped (R L270-286); it comes
   before the prompt is rendered and sends the stream's headers after 10 s, so later errors of that request can
   only be error chunks (H L417-427). The wait for a slot is another one, in the engine process, after the prompt
   is counted (EP L475, L1346-1380, L1417-1435, L1481-1489). Changed: 2.2, 2.4, row 0 of 2.6, 2.10.
5. **The `arguments` of a call are not written the same way everywhere.** Before: "compact JSON without spaces",
   and the same calls without streaming. Evidence: a stream writes the top level without spaces, but a list or an
   object value in Python's style with spaces, and escapes the pieces of a string value to ASCII (F L1624, L1647,
   L1659, L1692); the answer without streaming writes the whole object in Python's style with spaces and leaves
   out a call the cap cut off (O L104-106, L140-143, L199-202). Changed: 2.5, 2.7.
6. **Only a system message at position 0 stays a system turn.** Before: "the client's first system message"
   stays one and "later" ones become user turns. Evidence: Basalt turns every system or developer message at a
   position other than 0 into a user message, also the first one of a conversation (F L557-560). Changed: rule 3
   of 2.9, question 9, the corpus of I3.
7. **Basalt does not read `reasoning` on an assistant message.** Before: "the encoder also takes `reasoning`".
   Evidence: the front end builds the message for the encoder from `reasoning_content` alone (F L690-695), so the
   encoder's second name (ENC L231-234) never gets a value. Changed: 2.4, the reuse notes of 2.9.
8. **The speed test.** Before: a parameter `-Ports`; "the result of a test is the last `timings` it saw"; fact 9
   said the engine is judged by `timings` alone; no list of the tests. Evidence: `$Ports` is a fixed list in the
   script, 8080 to 8082 (ST L37); the total of a test with several streams is the summed `predicted_n` over the
   client's seconds (ST L682-683, L702); the slowest and fastest second come from the client's chunk counts
   (ST L664-669, L690-694, L704-706); which stream's figures are taken, summed or averaged (ST L695-701); the
   tests (ST L395-417). Changed: fact 9, 2.13, I10.
9. **`timings`.** Before: `predicted_n` are the generated tokens and "the per-token and per-second values follow
   from these". Evidence: the two rates use the engine's own count where it reports one (S L2644-2650); the
   recorded cut-off request has 29,918.2 ms, 7.265 ms a token and 137.6 tok/s, which is 4,118 tokens, beside a
   `predicted_n` of 4,110 (LIVE out/monitor_nomessages.json). `timings` is left out without engine clocks (S
   L2640-2641), and a request in several passes adds them up (S L2054-2060). Changed: 2.5, row 7 of 2.6, 2.13.
10. **Cline.** Before: Cline "renames it to `max_completion_tokens` for some models"; `reasoning_effort` "likely";
   `medium`, `minimal`, `none` and `max` REQUIRED "if it sends them"; a mode that writes tools as text; nothing
   about its key. Evidence, all read in the bundle: the rename is only for model names like `o1`, `o3`, `o4`
   and `gpt-5` to `gpt-9` (CL @7529300, @7478046, @7667103); what is sent for each thinking setting, and nothing
   at all with thinking off for a model entry without the capability `reasoning` (CL @7513900, @7518900,
   @10828580; CS); the `Authorization: Bearer` header (CL @2464300); no text mode for tools: the words of the old
   XML tool format are not in the bundle, and the request builder always hands the tools to the SDK
   (CL @7573800-7575500). Changed: 2.1, 2.2, 2.4, 2.8, question 1.
11. **Facts that were missing.** Added, each with its source where it stands: the `Host` and `Origin` checks, the
   403 and 415, and the listen address (2.2, 2.10); the query string and the trailing slash (2.2);
   `Expect: 100-continue` (2.2); the end of the body on HTTP/1.1 and the SDK's reading after `[DONE]` (2.1, 2.2);
   `/health` without a key (2.2, 2.11); the empty body (2.4, 2.10); a `model` that is not a string, the checks of
   roles, tools, calls and `max_tokens` (2.4, 2.10); what `tool_choice` does to the prompt (2.4, 2.9); a call
   inside the thinking and the order of the chunk kinds, `finish_reason` `stop` for a cancelled request (2.6);
   Basalt's memory of tool orders (2.9, rule 2), its own rule for the order of tool results (rule 7), and the
   engine's match by bytes for the model's own answer (2.9); the 501 for a GET (2.10); `started` against
   `started_at`, a null `prefill_done` (2.11); `/metrics` without `Accept`, `totals.since` and the totals file,
   three details of the monitor record (2.12); `POST /v1/messages/count_tokens` (2.14); the front-end times
   measured a second time (2.15).
12. **The experiments.** What each one had been missing:
   - I1: its two numbers could not tell the damage of a side request from a client that changes its history, and
     "tokens that were really new" was not defined. Now the script sends back what the server wrote, the test is
     `cached_tokens(k) >= prompt_tokens(k-1)` on every turn, and the count of kept conversations is the variable.
   - I2: no test that the short way gives the same ids; "58,000 tokens" belonged to another body than the one
     named (61,795). Now a test of equal ids on 1,000 pairs, and a second body with tool turns.
   - I3: compared token ids with `/tokenize`, which cannot see the segment borders (item 1). Now three steps, a
     corpus with the border cases, and the tool order counted apart.
   - I4: "without falling behind" had no measure; B read only the server's clock, which cannot show a proxy that
     lags; 7 tokens per event came from one run with every draft accepted. Now a 50 ms limit, the client's clock,
     four sizes and a rule for the decision.
   - I5: a reader that takes one event every 200 ms does not hold the server for a long time, the socket buffers
     take the text. Now a reader that stops, and a limit for the memory.
   - I6: nothing checked that the prefix was really reused, and one run per size. Now a condition on `cache_n`,
     five runs with the median, and what the clock covers.
   - I7: "under 1 ms" cannot hold for the context check, which needs the token count. Now two limits, and GPU
     kernels counted instead of "engine steps".
   - I8: polled `/props`, which llmtop reads once, and not the record of a running request, the largest answer;
     0.5 % had no measure of the noise. Now both.
   - I9: curl's `time_connect` is only the TCP handshake, and the client whose cost matters is LiteLLM's. Now two
     parts, and what HTTP/1.1 would oblige us to.
   - I10: `predicted_ms` and the client's time from first to last chunk differ by the first step by construction,
     and the total of several streams was not tested. Now three numbers.
13. **LiteLLM's cooldown** (question 8) was read as far as it is Python: 401, 402, 404, 408, 429 and every status
   outside 4xx are looked at, and a model with one server and no fallback is then not cooled down when
   `allowed_fails` is set on the router without a policy per kind of error (LL router_utils/cooldown_handlers.py
   L313-327, L511-518, L577-579, L806-823). The retry decision is in a compiled core and stays open.
14. **Small corrections**, most without a mark of their own: line numbers (TOP L334-430 to L344-432, ST L697-701
   to L695-701, H L1007-1033 to L1007-1036, Cline's offsets in 2.1); the 404 for a blank model name is `source`,
   not seen; "any GET" for the plain 404 was too wide (a GET on a POST route is a 405, on an unserved family a
   501); the cause "the pace of writing" in 2.15 had no source.

### What stays unverified

- **Cline and OpenCode on the wire.** No request of either was in the monitor and none was made. What they send
  is read from Cline's minified bundle and from the two configs (questions 1 and 2). One real request of each,
  read back from the monitor, settles it.
- **LiteLLM's retries**, and perhaps its cooldown, are decided in a compiled core that was not read (question 8).
- **Not exercised**, because seeing it needs generation: the answer room, its wrap-up and the two other closings
  (2.8); the wait for a slot and the wait for a loading model (2.2); an error chunk inside a stream and the
  exception of 2.4; a call inside the thinking (2.6); `tool_calls` without streaming and a call cut off by the
  cap (2.5, 2.7); forced calls (`tool_choice`). All are `source`.
- **The engine's clocks with several requests at once** (`batch_round.cpp`) were not read: the meanings of
  `prompt_ms` and `predicted_ms` in 2.13 are those of a request that runs alone.
- **The times of 2.15 that need generation** (prompt reads, writing, first byte) are the first writer's, one or
  two runs each, and were not repeated. The times without generation were repeated and scatter by about 25 ms on a busy
  machine.
- **Single points**: which client sends `Expect: 100-continue`; undici's default timeouts; whether the speed
  test's equal streams write equal text; how often a real session needs the engine's match by bytes (2.9); the
  exact `max_tokens` OpenCode sends through LiteLLM.
- `sure` in this file means seen once on the wire and found in the source. It does not mean tested over many
  inputs: the corpus of I3 is the test for that.
