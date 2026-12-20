# Basalt goldens

Reference outputs of a Basalt 0.7.1 server running Qwen4-35B-A3B, captured on 2026-12-07 by
`tools/golden/capture_basalt.py`. The reference model and the engine are compared with these files.

Basalt runs the same checkpoint with the same 4-bit experts, but with coarser forms of the other weights. Token ids
in these files are therefore exact expectations and log-probabilities are approximate; the section "Exact and
approximate" says which value is which. These files are what Basalt does, not the truth about the model: the
official model code stays the ground truth (`AGENTS.md`).

## In short

The files are used without the server. A file of a request holds the request, the answer as received, the token
ids the model read (`prompt.token_ids`) and, where the server gives log-probabilities, the token ids it wrote with
the 20 most likely tokens of every step (`output`).

- **Tokenizer:** encode `text` of every case in `tokenize.json` and of `tokenize_200kb.json`; expect `tokens`
  (the text of a control token becomes that token) and, in `tokenize.json`, `tokens_plain` (it stays ordinary text).
- **Chat format:** build the prompt from `request.body` of a file in `chat/`, `score/`, `copy/` or `agent/`; expect
  `prompt.token_ids`.
- **Model, step by step:** feed `prompt.token_ids` and then `output.token_ids` up to step `s`. For every `s` in
  `output.safe.positions` the model's most likely next token must be the entry of `output.safe.expected_ids` at
  the same place in the list. These are the steps where Basalt's best token leads its second-best by 1.0 or more
  in log-probability.
- **Model, writing greedily:** start from `prompt.token_ids`; the first `output.safe.greedy_prefix` tokens written
  must be those of `output.token_ids`. All of `copy/` is such a prefix: 361 to 439 tokens each.
- **Server:** send the requests of `agent/` and compare the shape of the answers.

`python -I tools/golden/capture_basalt.py --verify` checks the files against themselves without the server
(a few seconds); `--check` sends every request again to a running Basalt server and compares.

## The server

| | |
| --- | --- |
| Version | Basalt v0.7.1, commit `7f065b409ba365db6a44ad12d9b7e2fac203439d`, source tree unchanged |
| Started with | `basalt.exe serve <pack> --python <python> --host 127.0.0.1 --port 8085 --alias qwen4-basalt-nvfp4 --max-context 524288 --kv int8 --vision dynamic` |
| Engine process | `basalt.exe --serve --model <pack> --max-context 524288 --kv int8 --vision --gpu 0 --grammar on` |
| Its start-up line | `ctx=524288 kv=int8 spec=8 temp=1.0 top_p=0.95 top_k=20 vision=gpu0`, 64 slots |
| Pack | `Qwen4-35B-A3B-NVFP4-DFlash2.basalt` |

The first command is what `basalt-serve.ps1 -Context 524288` runs (the script is outside this repo; its own default
context is 262144). It starts a Python front end (HTTP, chat format, tokenizer), which starts the engine process.
Everything not named is Basalt's default. Speculative decoding is on: the engine reports `spec` 8, `mtp_max` 8 and
`lookup` 3, and the pack holds the DFlash 2 drafter. `server.json` holds what the server reports about itself.
The computer is described in `AGENTS.md`; nothing that names it is in this folder.

The pack was converted from the checkpoint and the drafter named in `AGENTS.md` ("Model files") with Basalt's
`tools/convert/convert.py` in four steps: `--checkpoint <dir> --ple-q iq4_nl`, then `--dense-i8 only`, then
`--hc-fp8 --drafter <dir>`, then `--one-copy`. By the converter's description and the engine's start-up log the
server computes with these forms (not checked here by reading the pack):

| Weights | Form in the pack |
| --- | --- |
| Routed experts | the checkpoint's NVFP4 codes and scales, unchanged |
| Dense projections of the layers (attention, GDN, QSA, shared expert) and the indexer's q and k | int8 rows, one FP32 scale per row |
| Hyper-connections | FP8 (E4M3) rows, one scale per row |
| Output head, token embedding | Q8_0 |
| N-gram table | IQ4_NL (4 bit) |
| Routers, convolutions, norms | as in the checkpoint |
| Keys and values of the attention cache (`--kv int8`) | int8 |

## What the server offers

Read from Basalt's front end (`serve/handler.py`, `serve/api/`, `serve/models/qwen4*.py`) and its engine's serve
code. What is marked "tried" was also sent to the server.

- **How a request is sent:** plain HTTP to `127.0.0.1:8085`, no key. A `POST` carries a JSON body with
  `Content-Type: application/json`. The script also sends `Accept: application/json` (`text/event-stream` for a
  stream) and writes the body as ASCII JSON, as Python's `json.dumps(body)` does. The server answers with HTTP/1.0
  and closes the connection: one request per connection.
- **Generation:** `POST /v1/chat/completions`, `/v1/completions`, `/v1/messages` (Anthropic), `/v1/responses`
  (OpenAI Responses), `/api/v1/generate` and `/api/extra/generate/stream` (KoboldCpp).
- **Tokenizer:** `POST /tokenize` with `{"content": text, "parse_special": true or false}` gives `{"tokens": [...]}`
  (`parse_special` is true when left out); `POST /detokenize` with `{"tokens": [...]}` gives `{"content": text}`;
  `POST /apply-template` with `messages`, `tools` and `reasoning_effort` gives `{"prompt": text}`;
  `POST /api/extra/tokencount` and `POST /v1/messages/count_tokens` only count.
- **State:** `GET /health`, `/props`, `/slots`, `/status`, `/v1/status`, `/metrics`, `/v1/models`,
  `/api/extra/version`, `/api/monitor`, `/api/logs`.
- **Control** (never called by the script): `POST /load`, `/unload`, `/sleep`, `/wake`, `/v1/vram`, `/v1/trace`,
  `/v1/answer_now`, `/api/monitor/clear`, `/api/pricing`, `/api/totals-reset`.
- **Raw prompt:** `POST /v1/completions` with `prompt` as text (a string, or a list of one string): no chat format,
  no thinking. The text of a control token in the prompt becomes that token, so a chat prompt written out as text
  is read as the chat endpoint reads it (`raw/10_chat_format.json`), and the start of a reply can be put behind it.
- **Token ids in a request:** not accepted anywhere. Tried: a list of ids as `prompt` gives HTTP 400,
  `prompt: a string or a list of strings (one completion; a list of one is taken)`.
- **Token ids in answers:** none, anywhere. Two things name the written tokens all the same. A log-probability
  entry carries its token's text and bytes. And a streamed `/v1/completions` answer comes as one chunk per written
  token: the front end sends the text of each token as soon as it has it (the bytes of a character that two tokens
  share are held back until the character is whole). The script uses both.
- **Log-probabilities:** chat completions (and the Messages and Responses dialects) with `logprobs: true` and
  `top_logprobs` from 0 to 20. Each generated token comes with its text, its bytes, its log-probability and up to
  20 alternatives. The numbers are natural logarithms of the model's own probabilities over the whole vocabulary,
  taken before temperature, penalties and grammar masks, printed with six decimals. Two written tokens get no
  entry: the `</think>` that closes the thinking and the token that ends the reply. `/v1/completions` gives no
  log-probabilities, streamed or not.
- **Scoring a given text:** no endpoint. `echo` on `/v1/completions` only puts the prompt text in front of the
  reply. `score/` and `copy/` are two ways around it. What else could force a given token was tried and is refused
  by this server as it was started (HTTP 400, nothing generated): `logit_bias` with
  `logit_bias: not supported beside other slots on this model`, and `grammar` and `grammar_schema` with
  `grammar, grammar_schema: start the server with --gbnf-grammar on`. Whether a server started with one slot, or
  with that option, would score a text token by token was not tried: the server must not be restarted for it.
- **Greedy output:** `temperature: 0`. Speculative decoding stays on; see "What was observed".
- **Thinking:** `reasoning_effort` with `off`, `low`, `high` (the default when left out) or `xhigh`. The front end
  reads `medium` as `high`, `max` as `xhigh` and `none` as `off`.

## Files

| File | Requests | What it holds |
| --- | --- | --- |
| `server.json` | | what the server reports about itself, and the 276 control tokens with their ids |
| `tokenize.json` | 77 texts | token ids from `/tokenize`, with and without control tokens |
| `tokenize_200kb.json` | 1 text | one text of 200,051 bytes and its 71,953 token ids |
| `raw/01..14_*.json` | 14, each sent plain and streamed | greedy raw completions, up to 96 new tokens, and the ids of the tokens written |
| `chat/01..14_*.json` | 14 | the same prompts as chat requests with thinking off: log-probabilities and 20 alternatives per token |
| `score/01..04_*.json` | 4, each sent 3 times | a fixed text forced by a JSON schema: the log-probability of each of its tokens |
| `copy/01..04_*.json` | 4 | the same texts repeated by the model when asked to: log-probabilities that repeat exactly |
| `agent/01..13_*.json` | 13 | chat completions as a coding agent sends them: tools, tool call, tool result, final answer |
| `reproducibility.json` | | the result of sending every request again (`--check`) |

53 JSON files, 13.1 MB in all; the largest is `score/01_prose_english.json` with 1.15 MB (`--verify` refuses a
file over 5 MB). All files are ASCII JSON (other characters as `\u` escapes) with rows of numbers packed on long
lines. A file of a request has these parts:

- `request`: method, path and the JSON body as sent.
- `response`: status, HTTP version, headers, seconds, SHA-256 of the body bytes, and the parsed `body`. Nothing of
  the answer is lost by storing it parsed: written again with Python's `json.dumps(body, ensure_ascii=False)` and
  encoded as UTF-8 it has the stored hash and the stored `Content-Length`, in every file (`--verify` checks it).
  The agent files also keep the body as received (`text`). A streamed response has `lines` instead: the lines of
  the event stream exactly as received, line ends included.
- `stream`, only in `raw/`: the same request sent with `"stream": true`, with its own `request`, `response` and
  `server_side`.
- `prompt`: what the model read: `token_ids` and `token_count`. For chat requests also the prompt `text`, its
  `segments` (each with `special`, `text`, `token_ids`) and two checks, true in every file: `count_matches_usage`
  (the server counted as many prompt tokens) and `same_text_from_apply_template` (the server's own
  `/apply-template` writes the same text).
- `output`, for requests with log-probabilities: what the model wrote, as rows with one entry per token:
  `token_ids`, `logprobs`, `margins` (best minus second-best log-probability at that step), `ranks` (place of the
  written token among the alternatives, 0 = the most likely, `null` = not among the 20), `top_ids` and
  `top_logprobs` (20 per step, most likely first). `layout` names the parts in order with their number of tokens:
  `reasoning`, `think_close`, `content`, `tool_call`, `end`. `text` is `/detokenize` of the ids.
  `smallest_margin` and `first_step_with_margin_below` (for 0.1, 0.5, 1.0 and 2.0; `null` = no such step) show
  where greedy decoding comes close to a tie. The `output` of a raw completion is described under
  "Greedy continuations".
- `output.safe`: the steps at which another implementation of the model must come to the same token. A step is an
  index into `output.token_ids`, counted from 0.
  - `margin`: 1.0. A step is safe when its most likely token leads the second by that much or more.
  - `positions`: the safe steps. `expected_ids`: the most likely token at each of them (`top_ids[step][0]`), in
    the same order.
  - `expected_is_written`: whether at every safe step that token is also the one written. It is, except in
    `score/`, where a grammar often held the reply to a less likely token.
  - `not_safe`: the steps with a smaller margin. `unknown`: the steps without a log-probability (`</think>`, the
    end token). `count` and `steps_with_logprob`: how many steps are safe, of how many with a log-probability.
  - `greedy_prefix`, where the model wrote freely (not in `score/`): the number of steps before the first one that
    is not safe. A greedy run of another implementation must write these tokens.
  - In `raw/`, where there are no log-probabilities, `positions` is `null` and `why` says so.
- `server_side`: `other_requests_running_at_start` and `other_requests_meanwhile` (0 in every file: no other
  client used the server during a request) and the server's own record of the request: prompt tokens reused from
  its cache, drafts offered and accepted.

`response.seconds` and the `timings` block of the bodies are speeds of this run and of no use as expectations.

**What is not in the files.** No name of the user or of the computer, no local path and no key: the script refuses
to write a file with those names, `--verify` looks for them again, and a separate search of every stored string for
paths and keys found none. The prompts were written for this purpose or are Basalt's documentation; the addresses in
them are examples (`example.com`, `192.0.2.17`, `0.0.0.0`, `127.0.0.1`, an invented hardware address). The only
person named in a prompt or a reply is Cai Lun, the inventor of paper, in the reply of `chat/09_chinese`. The
headers of the answers hold the server software's name (`BaseHTTP/0.6 Python/3.13.17`), the date and a request id.

## Where the token ids come from

The server reports no token ids, so they are derived, and every derivation is checked:

- **`/tokenize` itself** is compared with a second implementation of the checkpoint's tokenizer, written for this
  check from the tokenizer's pattern and merge rule (`class Tokenizer` in the script; it reads the pattern from the
  checkpoint's `tokenization_qwen4.py` without running that file). `--verify` runs it over all 77 texts in both
  modes, the 200 KB text and every segment of every prompt: the same ids everywhere. So the ids are the
  tokenizer's, not a habit of Basalt.
- **Prompt of a raw completion:** `/tokenize` of the prompt with `parse_special: true`. Check: the number of ids is
  the server's `usage.prompt_tokens`.
- **Prompt of a chat request:** the script writes Qwen4's chat format itself (`render_chat`) as a list of segments
  and tokenizes each segment on its own: fixed parts of the format with `parse_special: true`, text from the client
  or the model with `parse_special: false`. Checks: the count and the text, as above; and in `10_chat_format` one
  prompt went through both endpoints and gave the same ids and the same reply.
- **Segment by segment is the rule, not a shortcut.** No token spans two segments. In the six files of the second
  turn in `agent/` this decides the ids: the tool's result ends with a line feed and the format goes on with a
  line feed, which are two tokens (198, 198) and 434 prompt tokens in all, as the server counts. The whole prompt
  text tokenized in one go joins the two line feeds into one token and gives 433. In the other 43 prompts both
  ways give the same ids.
- **Tokens written in a chat completion:** each log-probability entry carries the token's bytes. A byte string
  names exactly one of the 248,044 base tokens in the checkpoint's `tiktoken.model` (no byte string occurs twice),
  and a control token is reported as its literal text. Checks, true in every file: the number of ids is
  `usage.completion_tokens` (`count_matches_usage`), and `/detokenize` of the ids is the text the server reported
  (`ids_spell_the_reply`).
- **Two written tokens have no entry:** the `</think>` (248069) that closes the thinking and the token that ends
  the reply. Both are in `output.token_ids`, with `null` as log-probability, margin and rank. The end token is
  written as `<|im_end|>` (248046), as the chat format has it; the server does not say whether the model wrote that
  or `<|endoftext|>` (248044). No request shows it either: this is the one id in these files that is assumed.
- **Tokens written in a raw completion:** the plain answer holds only text. The streamed answer of the same
  request comes as one chunk per token, and the bytes of each chunk's text name the token as above
  (`output.token_ids`). Checks, true in all 14 files: the chunks joined are the plain answer's text, with the same
  finish reason and usage (`stream_gives_the_same_reply`); there are as many chunks as the server counted written
  tokens (`count_matches_usage`). The reply text tokenized again (`token_ids_of_text`) gives the same ids in all 14
  (`same_as_the_text_tokenized`); that is true of these replies and not a rule, see the token rows of `score/`.
  The raw endpoint neither reports nor counts the token that ends a reply.

## The chat format

`prompt.segments` of the chat and agent files show it piece by piece. In short (`\n` is a line feed):

```
<|im_start|>system\nReasoning effort is set to EFFORT.<|im_end|>\n          EFFORT: off, low, high, xhigh
<|im_start|>system\nSYSTEM PROMPT OF THE CLIENT<|im_end|>\n
<|im_start|>user\nTEXT<|im_end|>\n
<|im_start|>assistant\n<think>REASONING</think>CONTENT<tool_call>\nCALL</tool_call><|im_end|>\n     an earlier reply
<|im_start|>tool\nRESULT\n<|im_end|>\n
<|im_start|>assistant\n<think>                                              with effort off: <think></think>
```

- With tools, the first system turn goes on after the effort line with two line feeds, a fixed text, one line of
  JSON per tool and the format of a call (see `agent/01_off_call.json`, `prompt.text`).
- `CALL` is `<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n`, one parameter block per
  argument. A string value is written as it is, any other value as JSON.
- An earlier reply always has its think block, empty when there was no reasoning. Reasoning and content are
  stripped of white space at both ends.
- The model writes `</think>` and then the answer or the tool call directly, with nothing between, and ends
  with `<|im_end|>`.
- Text of the client or of the model is tokenized on its own, as ordinary text, and never joins a token with
  the format around it (see "Where the token ids come from").

## Tokenisation: `tokenize.json`, `tokenize_200kb.json`

77 texts, 7,714 tokens in all: the empty string; English, German, French, Spanish, Chinese, Japanese, Korean,
Arabic, Hebrew, Russian, Greek, Hindi, Thai, Vietnamese, Turkish and Polish; emoji with joiners and flags;
combining marks; characters beyond the BMP; invisible and control characters; runs of spaces, tabs and newlines;
numbers, dates, units, mathematical symbols, punctuation; identifiers, URLs and paths; C++, Python, JavaScript,
Rust, JSON, Markdown, HTML, SQL, shell, YAML, TOML, a diff, a stack trace, a regular expression, CSV; very long
words (2,000 random letters, 600 digits, hexadecimal, base64, repeated letters); and eight texts with the characters
of control tokens.

Per text: `tokens` (control-token text becomes the control token: the server's default) and `tokens_plain`
(control-token text is ordinary text: how the chat format reads everything a client or the model wrote). The two
differ only in the eight `control_*` texts. `control_all` holds all 276 control tokens. `/detokenize` gave every
text back.

`tokenize_200kb.json` is one text mixed from the others in a fixed pseudo-random order (`big_text` in the
script), without control tokens: 200,051 bytes, 182,394 characters, 71,953 tokens; `text_sha256` is the SHA-256 of
its UTF-8 bytes.

## Greedy continuations: `raw/`, `chat/`

Each case is sent as a raw prompt to `/v1/completions` (`raw/`), and as the user message of a chat request with
thinking off, log-probabilities and 20 alternatives (`chat/`). Both with `max_tokens: 96` and `temperature: 0`.
The chat request does not read the same prompt as the raw one (the chat format is around it), so the two replies
differ; only `10_chat_format` sends the same prompt both ways: its raw prompt is the chat prompt written out.

Tokens: prompt, written, how it ended. The raw endpoint does not count the token that ends a reply, the chat
endpoint does. Margins are in log-probability. Safe steps and greedy prefix are those of the `chat/` file
(`output.safe`).

| Case | Prompt | `raw/` | `chat/` | Smallest margin | Safe steps | Greedy prefix |
| --- | --- | --- | --- | --- | --- | --- |
| `01_prose_story` | start of a story | 19, 96, length | 42, 63, stop | 0.012 | 44 of 62 | 5 |
| `02_prose_facts` | a sentence of facts | 25, 96, length | 48, 96, length | 0.042 | 83 of 96 | 0 |
| `03_code_python` | start of a Python function | 40, 96, length | 63, 96, length | 0.013 | 93 of 96 | 42 |
| `04_code_cpp` | start of a C++ function | 60, 53, stop | 83, 96, length | 0.800 | 95 of 96 | 62 |
| `05_json` | start of a JSON settings file | 79, 10, stop | 102, 96, length | 0.271 | 91 of 96 | 9 |
| `06_numbered_list` | start of a numbered list | 33, 96, length | 56, 96, length | 0.080 | 78 of 96 | 0 |
| `07_german` | German prose | 34, 96, length | 57, 96, length | 0.053 | 79 of 96 | 0 |
| `08_arithmetic` | lines of arithmetic | 61, 96, length | 84, 11, stop | 0.774 | 9 of 10 | 0 |
| `09_chinese` | Chinese prose | 21, 72, stop | 44, 96, length | 0.048 | 83 of 96 | 0 |
| `10_chat_format` | one prompt through both endpoints | 35, 8, stop | 35, 9, stop | 2.939 | 8 of 8 | 8 |
| `11_document_1500` | documentation and a question | 1452, 47, stop | 1475, 51, stop | 0.823 | 48 of 50 | 3 |
| `12_document_3000` | the same, longer | 2996, 96, length | 3019, 74, stop | 0.676 | 72 of 73 | 58 |
| `13_document_6000` | the same, longer | 5999, 66, stop | 6022, 96, length | 0.024 | 91 of 96 | 3 |
| `14_document_12000` | the same, longer | 11738, 77, stop | 11761, 96, length | 0.338 | 91 of 96 | 1 |

- The four long prompts put one prompt below the budget of the model's sparse attention (2,048 tokens) and three
  above it. Their text is Basalt's documentation, files of its `docs` folder: `platforms.md` (11);
  `architecture/multi-gpu.md` (12); `architecture/batching.md` and `architecture/continuous.md` (13);
  `configuration/index.md`, `configuration/gpus.md`, `configuration/diagnostics.md` and `running.md` (14). The
  text is cut after a paragraph so that the prompt stays under the aimed number of tokens. A question about one
  detail of the text follows, and the request to list the section headings, which makes the reply draw on places
  all over the text.
- In every chat file the written token is the most likely one at every step (`ranks` all 0). Of the 1,067 steps
  with a log-probability, 16 have a margin below 0.1, 60 below 0.5, 102 below 1.0 and 182 below 2.0: 965 steps are
  safe. A greedy prefix of 0 means that the first token already is a near-tie; the safe steps behind it still hold
  when the stored tokens are fed.
- `05_json` is a settings file on purpose. A package description was tried first, and the model went on with the
  name and mail address of a real developer, which must not be in test data.

**The `raw/` files.** Each raw request is sent twice: plain (`request`, `response`) and with `"stream": true`
(`stream`). The plain answer is the reference; the streamed one is kept for its chunks, one per written token.
`output` of a raw file holds:

- `finish_reason` and `text` of the plain answer.
- `token_ids`: the written tokens, each named by the bytes of its chunk. `count_matches_usage` and
  `stream_gives_the_same_reply` are true in all 14 files.
- `token_ids_of_text`: the reply text tokenized again, with `same_as_the_text_tokenized` (true in all 14) and
  `length_matches_usage`.
- `safe`: there are no log-probabilities on this endpoint, so nothing tells a sure token from a near-tie and
  `positions` is `null`, in 13 of the 14 files. These replies are what Basalt wrote and nothing more: a greedy run
  that differs from one of them has not shown a fault by that alone. Compare them last. `10_chat_format` is the
  exception: its prompt ids and its 8 written tokens are those of `chat/10_chat_format.json`, so that file's
  margins hold here too (`from` says so) and all 8 steps are safe.

## Scores of fixed texts: `score/`, `copy/`

The server cannot score a text it is given. Two requests come close; both use the same four texts (English prose,
German prose, a Python module, a C++ header; 1,353 to 2,018 characters).

**`score/`: the text forced by a JSON schema.** The request asks for a text on the subject and carries a
`response_format` whose schema allows one value only: `{"text": <the text>}`. The model never sees the schema.
At every step the grammar leaves only tokens that go on with that JSON document, the model's most likely one among
them is written, and the log-probability reported is the unmasked one. So each token of the text gets the
probability the model gave it, however unlikely, and the 20 most likely tokens come with it.

| File | Prompt tokens | Tokens scored | Sum of log-probabilities | Written token was the most likely | Was outside the 20 alternatives |
| --- | --- | --- | --- | --- | --- |
| `01_prose_english` | 54 | 513 | -1397.028 | 276 | 65 |
| `02_prose_german` | 54 | 521 | -1839.457 | 269 | 115 |
| `03_code_python` | 58 | 475 | -499.975 | 408 | 26 |
| `04_code_cpp` | 56 | 428 | -232.384 | 378 | 10 |

- What is scored is the JSON document, not the bare text: the wrapper `{"text": "` ... `"}` and the text with JSON
  escapes (a line feed is the two characters `\n`).
- The grammar fixes the characters of the text, not the tokens. Where several tokens go on with it, and in the
  white space of the wrapper, the model chooses: the four replies start with `{"text":"`, `{"text": "` and
  `{\n  "text": "`, and words are often cut into unusual pieces. The token row is therefore not the tokenizer's
  row for the document. To compare, feed `output.token_ids`; do not tokenize the text again.
- These are the only files whose answers were not always the same (see "What was observed"). Each request is sent
  three times; the file holds the answer of most runs, and `output.runs` says how far the runs agree
  (`steps_alike_in_all_runs`, `all_runs_alike`). In the stored capture all three runs of all four texts agree.
- `output.safe`: 298 of 513, 361 of 521, 422 of 475 and 388 of 428 steps are safe. At 288 of these 1,469 steps
  the grammar forced another token than the most likely one, so `expected_ids` is not the row of written
  tokens here. The steps hold when the stored tokens are fed ("How to compare", 3). There is no
  `greedy_prefix`: the model did not write freely.

**`copy/`: the text repeated by the model.** The request holds the text and asks to repeat it exactly; nothing
holds the model to it. This is plain greedy decoding, which repeated exactly in every check.

| File | Prompt tokens | Tokens scored | Sum of log-probabilities | Smallest margin | The reply is |
| --- | --- | --- | --- | --- | --- |
| `01_prose_english` | 490 | 439 | -0.000742 | 7.712 | the text |
| `02_prose_german` | 412 | 361 | -0.012834 | 5.912 | the text |
| `03_code_python` | 467 | 415 | -0.162516 | 2.513 | the text without its last line feed |
| `04_code_cpp` | 455 | 403 | -0.001373 | 8.079 | the text without its last line feed |

Here the written ids are the tokenizer's ids of the reply, and every step has a wide margin: an implementation of
the model has to write all four replies token for token. The log-probabilities say little (the model is sure of
every token); the files test that a text is carried over exactly through the attention. In `output.safe` every step is
safe and `greedy_prefix` is the whole reply but its end token, which has no log-probability: 439, 361, 415 and
403 tokens.

## Coding-agent requests: `agent/`

One short task in two turns, with a system prompt and two function tools (`read_file`, `run_command`). Turn 1:
the user asks what port a configuration file sets, and the model calls `read_file`. Turn 2: the reply of turn 1 is
sent back as a client got it (with its `reasoning_content` when there was one), then the tool's result; the model
gives the final answer. Each turn is sent plain, with log-probabilities and streamed, with thinking off and with
effort high: twelve files, and a thirteenth for a stream with log-probabilities. Six requests were asked for;
the others cost a few seconds and give the token ids of every reply. All use `temperature: 0`,
`max_tokens: 2048` and `tool_choice: "auto"`; the streamed ones add `stream_options: {"include_usage": true}`.

| Files | Effort | Turn | Prompt tokens | Written tokens | Reused from the cache | Ends with | Written parts (tokens) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `01_off_call`, `02_..._logprobs`, `03_..._stream` | off | 1 | 347 | 28 | 0 | `tool_calls` | tool call 27, end 1 |
| `04_off_answer`, `05_..._logprobs`, `06_..._stream` | off | 2 | 434 | 19 | 374 | `stop` | content 18, end 1 |
| `07_high_call`, `08_..._logprobs`, `09_..._stream` | high | 1 | 346 | 50 | 0 | `tool_calls` | reasoning 21, `</think>` 1, tool call 27, end 1 |
| `10_high_answer`, `11_..._logprobs`, `12_..._stream` | high | 2 | 454 | 52 | 395 | `stop` | reasoning 32, `</think>` 1, content 18, end 1 |
| `13_high_call_stream_logprobs` | high | 1 | 346 | 50 | 0 | `tool_calls` | as `08` |

Each file also has `reply`: the message, finish reason and usage a client ends up with (for a stream, put together
from its chunks). The three ways of sending a request gave the same reply.

The five files with log-probabilities (`02`, `05`, `08`, `11`, `13`) also have `output`: the token rows and the
safe list, as in `chat/`. With thinking off every step is safe: 27 of 27 in `02` and 18 of 18 in `05`, so a
greedy run has to write the whole tool call and the whole answer. With effort high 41 of 48 steps are safe in
`08` and `13` and 43 of 50 in `11`; six of the seven others lie in the thinking, the first of them at step 0
(`08`, margin 0.97) and step 1 (`11`), so `greedy_prefix` is 0 and 1 there. Feed the stored tokens to test the
steps behind.

What defines the response format:

- **Plain** (`response.text`, `response.body`): keys in the order `id`, `object`, `created`, `model`, `choices`,
  `usage`, `timings`. The choice has `index`, `message`, `finish_reason`. The message has `role` and `content`,
  then `reasoning_content` only when there was thinking, then `tool_calls` only when there is a call. With a
  tool call `content` is `null` and `finish_reason` is `tool_calls`. A tool call is
  `{"id": "call_" + 24 hex digits, "type": "function", "function": {"name", "arguments"}}`, the arguments a JSON
  text written with a space after colon and comma: `{"path": "config/server.toml"}`. `usage` has
  `prompt_tokens`, `completion_tokens`, `total_tokens` and `prompt_tokens_details.cached_tokens`.
- **Log-probabilities:** the choice gets a fourth key, `logprobs`. It has `content` (a list, empty when there
  was no content), `reasoning_content` only when there was thinking, and `tool_calls` only when there is a call:
  a list of `{"index", "content"}`. Every list holds one `{"token", "logprob", "bytes", "top_logprobs"}` per token.
- **Streamed** (`response.lines`): `data: {json}` lines, each followed by an empty line; lines end with a line
  feed. First a chunk whose delta is `{"role": "assistant", "content": ""}`; then one chunk per piece of
  `reasoning_content`, `content` or tool call; then a chunk with an empty delta, the `finish_reason`,
  `"usage": null` and `timings`; then a chunk with `"choices": []` and the `usage`; then `data: [DONE]`.
  A tool call starts with a chunk that has `index`, `id`, `type`, the function's `name` and empty `arguments`;
  the arguments follow in pieces. With log-probabilities (`13`), a chunk's choice carries `logprobs` for the
  tokens of that chunk, in the same three lists; some chunks of a tool call carry none.
- The streamed arguments are written without spaces (`{"path":"config/server.toml"}`), the plain ones with.
  A client that parses the JSON sees no difference; one that compares texts does.
- `: keep-alive` comment lines, each followed by an empty line, come after the first chunk and before the first
  token: 5 in the streams of turn 1 and 11 in those of turn 2. They come from the server's waiting loop; do not
  count on their number.
- HTTP: the server answers with HTTP/1.0 and closes the connection. Headers of a plain answer: `Server`, `Date`,
  `Content-Type: application/json`, `Content-Length`, `X-Request-Id` (the completion id). Of a stream: `Server`,
  `Date`, `Content-Type: text/event-stream`, `Cache-Control: no-cache`, `X-Accel-Buffering: no`, `X-Request-Id`.
- Ids (`chatcmpl-` or `cmpl-` and 24 hex digits, `call_` and 24 hex digits), `created` and `timings` change with
  every request.

Turn 2 and the cache: the server still holds the conversation of turn 1 and reads on from the tokens the model
wrote, up to but without the end token (374 of 434 and 395 of 454 prompt tokens reused). The reply sent back as
text gives the same ids here (`prompt.same_ids_with_the_models_own_reply`), so the prompt has one reading.
With `max_tokens: 2048` and thinking on, the server keeps room for the answer: it would end the thinking after
1,520 tokens. No request here comes near that.

## Exact and approximate

**Exact.** Another implementation must give the same values:

- Every id in `tokenize.json` and `tokenize_200kb.json`, in both modes, and the texts back from the ids.
- `prompt.token_ids` (and `prompt.text`) of every request: the prompt a server has to build from the request
  body. For a test of the model alone they are simply the input: a `chat/` file needs no chat format.
- The most likely token at every safe step, given the tokens before it: `output.safe.expected_ids` at
  `output.safe.positions`. That is 965 steps in `chat/`, 1,469 in `score/`, all 1,618 in `copy/`, 170 in the five
  `agent/` files with log-probabilities and 8 in `raw/10`.
- The shape of the answers in `agent/`, apart from what is listed there as changing.

**Approximate.** Expect differences:

- Every log-probability. Basalt computes with int8 dense projections, FP8 hyper-connections, an 8-bit head and
  embedding, a 4-bit n-gram table and an int8 attention cache; only the routed experts are the checkpoint's own
  values. How far that moves a log-probability is not measured here. The first comparison with the reference
  model will show it, and the tolerance should come from that comparison.
- The most likely token at a step in `not_safe`, and with it the rest of a free-running reply.
- The order of alternatives that lie close together, and which token is the 20th.
- The token path of `score/`: it depends on near-ties among the tokens the grammar allows. Its safe steps do not
  depend on it, as long as the stored tokens are fed.
- `raw/` (but `10`): the written ids are known, the margins are not.

**How to compare.**

1. Tokenizer: encode every text of `tokenize.json` both ways and decode the ids.
2. Chat format: build the prompt of every chat, score, copy and agent request from `request.body` and compare
   with `prompt.token_ids`.
3. Model, step by step: feed `prompt.token_ids` and then `output.token_ids` one at a time, whatever the model
   itself would have written. Before feeding the token of a step in `output.safe.positions`, require the model's
   most likely token to be the matching entry of `output.safe.expected_ids`. In `score/` that is often not the
   token fed next (`expected_is_written` is false there: at 288 of the 1,469 safe steps the grammar forced another
   token); feed `output.token_ids` all the same. Steps in `unknown` (`</think>`, end token) are fed and not
   compared. A near-tie then costs one step, not the rest of the file. Where the log-probabilities are compared
   too, compare the model's distribution with `top_ids` and `top_logprobs` of the step.
4. Model, free-running: a greedy run from `prompt.token_ids` must write the first `output.safe.greedy_prefix`
   tokens of `output.token_ids`. After the first step that is not safe the run may leave the stored reply; from
   there only step 3 says anything.
5. Server: send the requests of `agent/` and compare the answers' shape.

The margin of 1.0 is the line this folder draws between "must match" and "may differ". It is measured on
Basalt's numbers, which come from coarser weights than the checkpoint's; that a lead of 1.0 survives the step to
the exact weights is an assumption until the first comparison with the reference model. Where the reference model
and Basalt disagree at a safe step, find out which of the two is wrong before changing our code. To draw the line
elsewhere, change `SAFE_MARGIN` in the script and run it with `--derive`: the lists are computed again from the
stored answers, without the server.

## What was observed

- **Plain greedy requests repeat exactly.** `reproducibility.json` is the last check (2026-12-07, 21:52 UTC), made
  after the last capture: all 51 files the same, 101,073 log-probabilities compared, largest difference 0.000000,
  the 14 streamed raw answers again in the same 1,005 chunks, no other client on the server meanwhile. Before it:
  three earlier checks (one of them of a trial run with other prompts), four single requests sent again
  (`chat/01`, `chat/13`, `raw/14`, `copy/03`), and a second capture of `raw/` and `chat/` an hour after the first,
  which gave every token, every log-probability and every alternative of the 14 chat files again and the same 14
  raw texts (the folder holds the second). In all, more than 200 repeats of raw, chat, copy and agent requests,
  and none differed. It made no difference whether the server read the prompt anew or took it from its cache (up
  to 11,756 of 11,761 tokens reused), nor whether the answer was streamed. The last check ran while other programs
  kept the processor fully loaded, which made it three times as long and changed no value.
- **Drafts do not show in the answers.** How many drafts the server offers and accepts differs between identical
  requests (`server_side.request_record`). For `chat/14_document_12000` it offered 107, 101 and 103 and accepted
  75, 75 and 72 in three runs, and wrote the same 96 tokens with the same log-probabilities each time.
- **One answer under a schema did not repeat.** The first capture of `score/03_code_python` differs from the
  twelve later runs of the same request, which agree with each other. Its first 83 tokens and their
  log-probabilities are the same. At the next step the written token is still the same, but the whole
  distribution lies a little differently: the most likely token has -0.100575 in the first capture and -0.090876
  in the others, the written (forced) token -16.142366 and -16.439697, and the 20 alternatives differ by up to
  0.22. One step later two allowed tokens are 0.06 apart and the choice went the other way; from there the two
  answers cut the same characters into different tokens (469 and 475 in all). The cause was not found: no other
  request ran, every expert was in the server's GPU cache both times, and later runs agree whether the prompt
  came from the cache or not. The other three texts gave one answer in every run. The stored file is the answer
  of the later runs. It was seen once in about 50 runs under a schema (trial runs included) and never in a plain
  greedy request; whether a plain request can be hit as well is not known.
- **What Basalt says of itself.** Its documentation (`docs/architecture/batching.md`) says that a request alone
  in its slot gives bit for bit the tokens of a server with one slot, and that greedy requests running at the
  same time each give the tokens they give alone; only experts computed on the CPU can make a request depend on
  its neighbours. These captures ran one request at a time, and the server reports a place on the GPU for every
  expert (`server.json`: `expert_slots` and `expert_total` are both 10,240). By that description an answer
  should have one value. The deviation above does not fit it, and nothing here explains it.
- The script counts the server's requests before and after each of its own. No other client's request ran
  during a stored request. Other clients did use the server between the runs.

**What to trust.**

| Value | Trust |
| --- | --- |
| Ids of `tokenize*.json`, `prompt.token_ids` | exact: the server's count, the server's tokenizer and a second tokenizer agree |
| Written tokens of `raw/`, `chat/`, `copy/`, `agent/`, and their log-probabilities and alternatives where given | what this server computes, the same in every repeat, to the last printed digit |
| `score/01`, `02`, `04` | the same in every run so far |
| `score/03` | the answer of all runs but the first; a run of Basalt may differ from step 83 on, by up to 0.3 in a log-probability and in the token path after it |
| The end token (248046) at the end of `output.token_ids` | assumed: the server does not report it |
| Every log-probability as a statement about the model | approximate: Basalt's weights are coarser, by an amount not measured here |
| The safe lists | computed from the stored log-probabilities (`--verify` computes them again); the margin of 1.0 is a rule, not a measurement |

## Running it again

```
python -I tools/golden/capture_basalt.py --verify                 the stored files alone: seconds, no server
python -I tools/golden/capture_basalt.py --check --report tests/golden/basalt/reproducibility.json
python -I tools/golden/capture_basalt.py                          all sections: about 2 minutes of requests
python -I tools/golden/capture_basalt.py --only score,copy        some sections
python -I tools/golden/capture_basalt.py --only greedy --case 05  one case
python -I tools/golden/capture_basalt.py --derive                 the output parts and safe lists again, no server
```

- `--verify` needs only the files and the checkpoint's `tiktoken.model` (`--vocab`; the control tokens come from
  `server.json`). It prints one line per file and ends with 1 if a file has a problem. Checked: a file is ASCII
  JSON as the script writes it, at most 5 MB, without the name of the user or the computer; the stored answer has
  the hash and length of the bytes received; the prompt is the chat format of the request, and its ids are as
  many as the server counted, spell the prompt and are the ids of the script's own tokenizer for every segment;
  the output rows, margins and safe lists are what the stored answer gives; the three ways of sending an agent
  request gave one reply. The own tokenizer needs the `regex` module and the checkpoint's
  `tokenization_qwen4.py` beside `tiktoken.model`; without them the other checks still run.
- `--derive` computes `output` of every request file again from the answer stored in it and writes the files that
  change. Use it after changing `SAFE_MARGIN`.
- Everything else needs the Basalt server at `http://127.0.0.1:8085` (`--base`); a capture also needs Basalt's
  `docs` folder for the long prompts (`--docs`) and `tiktoken.model`. The defaults are the places `AGENTS.md`
  names. Python's standard library is enough. The script sends one request at a time, none longer than about
  6 seconds in the stored capture (limit 60), and never calls a control endpoint.
- A capture writes the files anew. With the same server and pack only ids, times, `timings`, the hashes of the
  bodies and the counts of reused tokens and drafts change (and, rarely, a `score/` file, see above).
- `--check` sends every stored request once more (the raw ones plain and streamed), compares all but ids, times
  and reused-token counts, prints one line per file and ends with 1 if a file differs. It sends 344 requests and
  took about 70 seconds on a quiet computer and 194 seconds while another program kept the processor busy.
  `--tolerance` allows a difference in the log-probabilities.
- `--salt TEXT --out DIR` is for trial runs: the text goes in front of every prompt, so the trial does not warm
  the server's cache for the real prompts.
- The script refuses to write a file that holds the name of the user or of the computer.

## Text by others

The prompts of `raw/11` to `raw/14` and `chat/11` to `chat/14` hold text of Basalt's documentation, which is under
the MIT License:

```
MIT License

Copyright (c) 2026 Jesús Gulfo

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
