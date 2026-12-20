# 11 Chat format: prompt encoding and reply parsing

How Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, tokenizer "tekken v15") turns a chat request into
token ids, and how its reply is split into thinking, text and tool calls. Text inside the prompt is tokenized as in
`10-tokenizer.md`. All ids below are final model ids (special tokens 0..999, base tokens rank + 1000).

Reference implementation: `tools/chat_ref.py` (request -> ids, ids -> parsed reply; slow, Python, uses
`tools/tekken_ref.py`). Its worked examples and parser cases are in `tools/chat_examples.json` and in sections 7-8.

## 1. Sources and which one decides

| Source | What it is | Used for |
| --- | --- | --- |
| mistral-common `InstructRequestNormalizerV15` + `InstructTokenizerV15` (main branch and v2.0.0rc1, identical for these classes) | Mistral's own encoder; Mistral's vLLM fork requires mistral_common >= 2.0.0rc1 and encodes every Mistral request with it (`--tokenizer-mode mistral`, chat templates refused) | **The ground truth for the prompt.** |
| `tekken.json` `model_settings_builder` (on disk) | allowed `reasoning_effort` values and the default | effort values, default `high` |
| Mistral's vLLM fork (`Mistral5-NemoChonk-Preview`): `vllm/parser/mistral.py`, the parser engine, `tokenizers/mistral.py`, the Rust parser | the official serving stack | **The ground truth for reply parsing** and for request checks |
| llama.cpp PR 35028 (merged 2026-12-17), `models/templates/mistralai-NemoChonk.jinja` | a Jinja rendering of the same format | cross-check only: agrees with mistral-common for everything in this file |
| Model card (`README.md` on disk) | usage notes | effort levels, sampling |

All of these were read, none was run. The ids were computed by `tools/tekken_ref.py`, an independent implementation;
no Mistral code was available to check them against (see section 9).

## 2. Token ids used by the chat format

| id | token | role in the format |
| ---: | --- | --- |
| 1 | `<s>` | BOS, once at the very start |
| 2 | `</s>` | end of every assistant turn; **the only stop token** |
| 3 / 4 | `[INST]` / `[/INST]` | around user text |
| 5 / 6 | `[AVAILABLE_TOOLS]` / `[/AVAILABLE_TOOLS]` | around the tools JSON |
| 7 / 8 | `[TOOL_RESULTS]` / `[/TOOL_RESULTS]` | around one tool result |
| 9 | `[TOOL_CALLS]` | starts one tool call (name follows) |
| 17 / 18 | `[SYSTEM_PROMPT]` / `[/SYSTEM_PROMPT]` | around a system message |
| 32 | `[ARGS]` | between tool name and arguments JSON |
| 33 | `[CALL_ID]` | **not used** by v15 (ids are never encoded) |
| 34 / 35 | `[THINK]` / `[/THINK]` | around thinking (`[/THINK]` has `is_control: false` in tekken.json; it is still a special token, id < 1000) |
| 36 / 37 | `[MODEL_SETTINGS]` / `[/MODEL_SETTINGS]` | around the settings JSON |
| 10, 12, 13 | `[IMG]`, `[IMG_BREAK]`, `[IMG_END]` | images; out of scope here (text only) |

Special tokens are never produced from text: the text `[INST]` inside a user message is tokenized as ordinary
bytes (`10-tokenizer.md` section 6). The encoder inserts special ids directly.

## 3. Reading the request

### 3.1 Messages

Roles: `system` (`developer` is the same), `user`, `assistant`, `tool`. Content is a string or a list of parts.
Text parts (`{"type": "text", "text": ...}`) are the only parts in scope; mistral-common also accepts image parts
(user, tool) and thinking parts (`{"type": "thinking", "thinking": ..., "closed": true}`, assistant only; a thinking
part in a system message is an error).

An assistant message may carry its past thinking as a top-level `reasoning_content` (SGLang style) or `reasoning`
(vLLM style) string. If both are present they must be equal (else 400). A non-empty value becomes a closed thinking
part placed **before** the message's content. Having both such a field and thinking parts in `content` is an error.
An empty string means no thinking.

`tool_calls[i]`: `id` (required: non-empty and not `"null"`), `function.name`, `function.arguments` (a JSON string as
in OpenAI, or an object). The tool message's `tool_call_id` is required; its `name` is optional and ignored.

Names (tool definitions and calls) must match `^[a-zA-Z0-9_-]{1,64}$` (mistral-common rejects others).

### 3.2 Reasoning effort

`tekken.json` allows exactly `low`, `high`, `max`, accepts a missing value, and resolves a missing value to `high`.
mistral-common rejects any other string; vLLM answers 400. The model card lists Low / High (default) / Max.

There is **no "off"**: every prompt with a user message carries an effort. Whether `low` still thinks, and how much,
is not documented (see section 9).

Nibbler suggestion (a Nibbler decision, more lenient than mistral-common so that existing clients keep working):

| request value | effort sent |
| --- | --- |
| missing / null | `high` |
| `none`, `minimal`, `low` (Nibbler `Effort::off`, `Effort::low`) | `low` |
| `medium`, `high` (`Effort::high`) | `high` |
| `xhigh`, `max` (`Effort::xhigh`) | `max` |

If a hard "no thinking" is wanted, the only lever is at sampling: ban id 34 `[THINK]` for the reply. That is not in
any Mistral source and is unmeasured.

### 3.3 Response format

`response_format` adds a `json_schema` entry to the settings JSON:

- `{"type": "text"}` or missing: nothing.
- `{"type": "json_object"}`: `{"anyOf": [{"type": "object"}, {"type": "array"}]}`.
- `{"type": "json_schema", "json_schema": {"name": ..., "schema": S, "strict": ...}}`: `S` exactly as sent, key
  order kept (only the top level of the settings object is sorted). `S` must be a valid Draft 7 schema (else 400).

vLLM additionally enforces the format with a grammar; that is not part of the prompt.

### 3.4 Tools

Each tool is shown as

```
{"type": "function", "function": {"name": N, "description": D, "parameters": P}}
```

in this key order; `description` is `""` when missing, `parameters` is `{}` when missing, `strict` is dropped,
`P` keeps the client's key order. The whole list is one JSON array.

`tool_choice` and `parallel_tool_calls` do **not** change the prompt. vLLM enforces them with a grammar during
sampling (section 6.6).

### 3.5 What mistral-common (vLLM uses its "test" validation mode) rejects

- an empty message list; a single message that is not user or system; a first message that is a tool message;
- role order violations: allowed successors are system -> user/assistant/system, user -> assistant/system/user,
  assistant -> assistant/user/tool, tool -> assistant/tool/user;
- an assistant message following unanswered tool calls, or more tool results than calls (the count of tool messages
  after an assistant message with calls must equal its number of calls before the next assistant message);
- with more than one message: a last message that is an assistant message without `prefix: true` (a last system
  message passes this check);
- an assistant message with neither content nor tool calls;
- a `reasoning_effort` outside low/high/max, an invalid JSON schema.

## 4. Normalizing the messages (InstructRequestNormalizerV15)

Done before encoding, on the message list in order:

1. **Runs of consecutive messages of the same role** are grouped (`developer` counts as `system`).
2. **system**: each message stays separate (never merged, never moved). Its text parts are joined with `""`.
3. **user** run -> one user message. Text is joined like this: text parts of one message with `""`, text of
   different messages with `"\n\n"` (only between two pieces of text that are both present: an empty message or
   content adds nothing, and text that follows a non-text part starts fresh).
4. **assistant** run -> one assistant message: content joined as for user (thinking parts stay where they are and
   split the text), tool calls concatenated in order, `prefix` = any message's `prefix`.
5. **tool** run -> each result stays a separate message, but the run is **stably sorted into the order of the calls**:
   key = position of `tool_call_id` among the call ids collected from the assistant groups since the previous tool
   run (ids not found sort last), then the original position. This matters because ids are never encoded: the
   results are matched to the calls by order alone.
6. **tool call arguments**: `null` or `""` -> `"{}"`; a string is parsed with `json.loads`; if it parses, the value
   is kept (and re-dumped later), if not, the raw string is kept (and later dumped as a JSON string literal, quotes
   and escapes included). An object stays an object.
7. Tool message content is kept as sent (v15 does not reformat JSON results).

Past thinking is **never dropped**: whatever thinking the client sends back is encoded, in every turn, before or
after the last user message. (Qwen's template drops old thinking; this format does not. The model card's own
multi-turn tool example simply does not send it back.)

## 5. Encoding: messages -> ids

```
prompt      := BOS message*
BOS         := <s>                                             id 1, always
message     := system | user | assistant | tool

system      := [SYSTEM_PROMPT] text(content) [/SYSTEM_PROMPT]              17 ... 18
user        := tools? settings? [INST] text(content) [/INST]               3 ... 4
               (tools? settings? only on the FIRST user message of the conversation)
tools       := [AVAILABLE_TOOLS] text(json.dumps(tool list)) [/AVAILABLE_TOOLS]   5 ... 6, only if tools given
settings    := [MODEL_SETTINGS] text(json.dumps(settings)) [/MODEL_SETTINGS]     36 ... 37, always (effort is never empty)
assistant   := part* call* </s>?                                           </s> = 2, left out when prefix
part        := text(t)                                    a text part
             | [THINK] text(thinking) [/THINK]?           34 ... 35; 35 left out when the part has closed = false
call        := [TOOL_CALLS] text(name) [ARGS] text(json.dumps(arguments))  9 ... 32 ...
tool        := [TOOL_RESULTS] text(content) [/TOOL_RESULTS]                7 ... 8
```

Rules:

- `text(s)` = `10-tokenizer.md` encode of `s` on its own (no BOS, specials never recognized). Every piece is
  tokenized **separately**; pieces are never concatenated before tokenizing. An empty piece gives no ids.
- `json.dumps` means Python's defaults with `ensure_ascii=False`: separators `", "` and `": "`, no newlines,
  non-ASCII written raw, `"` `\` and control characters escaped (`\n`, `\t`, `\u001b`, ...), floats in Python `repr`
  form (`1.5`, `1e+20`), key order as given. Nibbler's `src/json` `dump()` reproduces this (with `ensure_ascii` off).
- settings object: `{"reasoning_effort": E}` plus `"json_schema": S` when a response format asks for one; **top-level
  keys sorted**, so `json_schema` comes first. Example: `{"reasoning_effort": "high"}`.
- The system message is encoded where it stands (not moved to the front, not merged). With a system message first,
  the prompt starts `<s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT][MODEL_SETTINGS]...`.
- Tools and settings go before the **first** user message, so they sit early in the prompt and stay put as the
  conversation grows: the prompt prefix stays the same from turn to turn as long as system, tools and effort stay
  the same. Changing the effort between turns changes the prompt from the settings block on.
- A conversation without any user message has no tools and no settings block.
- Assistant text is encoded as is, except in a `prefix` message whose content is a plain string: there the trailing
  spaces (only `" "`) are removed. Nothing else is stripped anywhere.
- Tool call ids and tool names in tool messages are not encoded. `[CALL_ID]` (33) is unused.

**Where generation starts.** There is no assistant header. The prompt ends with `[/INST]` (4) or `[/TOOL_RESULTS]`
(8), and the model's first token follows directly: `[THINK]` (34), text, or `[TOOL_CALLS]` (9). With a prefix
assistant message the model continues its last token. Note: the reply's thinking is not opened by the prompt; the
model opens it itself with id 34 (unlike Qwen, where the template ends inside `<think>`).

**Stopping.** The model ends every reply with `</s>` (2). No other stop token exists in the format.

**Sampling** (model card): `temperature=1.0`, `top_p=1.0`, `min_p=0.005`; lower `top_p` "increases the chance of
endless generations".

### 5.1 Other APIs mapped onto these messages

- **Anthropic Messages**: top-level `system` -> one system message first. Assistant `thinking` blocks -> closed
  thinking parts in place (`redacted_thinking` cannot be shown; drop it); `text` -> text parts; `tool_use` ->
  `tool_calls` (`input` object -> arguments). A user message holding `tool_result` blocks -> one tool message per
  result (in the order of the calls; content blocks' text joined), then a user message with the remaining text, if
  any. `tool_choice` as in 6.6.
- **Responses**: `instructions` -> system; `message` items by role; `reasoning` items -> thinking before the next
  assistant output; `function_call` items -> tool calls of the current assistant message; `function_call_output` ->
  tool messages.

## 6. The reply and how to parse it

### 6.1 What the model writes

Generation starts in plain text. Typical forms:

```
[THINK] reasoning [/THINK] answer </s>
[THINK] reasoning [/THINK] [TOOL_CALLS] name [ARGS] {json} ([TOOL_CALLS] name [ARGS] {json})* </s>
answer </s>                                  (no thinking)
text [TOOL_CALLS] name [ARGS] {json} </s>    (text, then calls)
```

All markers are single special tokens. The parser decides **by token id**, never by text.

### 6.2 State machine

States: `content` (start), `reasoning`, `name`, `args`. Marker tokens:

| state | `[THINK]` 34 | `[/THINK]` 35 | `[TOOL_CALLS]` 9 | `[ARGS]` 32 |
| --- | --- | --- | --- | --- |
| content | -> reasoning | ignored (absorbed) | new call -> name | text |
| reasoning | ignored (absorbed) | -> content | ends reasoning, new call -> name | text |
| name | text | text | text | -> args |
| args | text | text | ends the call, new call -> name | text |

- "text" = the marker's own spelling (`[ARGS]` etc.) is appended to the current state's text (vLLM's behavior for an
  unmatched marker).
- `</s>` (2) ends the reply (finish `stop`). Any other special token (id < 1000, not in the table) is dropped.
- In state `name`, an ordinary token containing `{` switches to `args` at the brace; the brace and what follows
  belong to the arguments (fallback for `name{...}` without `[ARGS]`; the grammar never produces it).
- A call ends at the next `[TOOL_CALLS]`, at `</s>`, or at the end of output. Text after the arguments JSON stays in
  the arguments buffer and is cut off in 6.3.
- Reasoning may appear more than once and text may stand on both sides of a think block: all content text is
  concatenated (`Before\n` `[THINK]r[/THINK]` `\nAfter` gives content `Before\n\nAfter`), all reasoning likewise.

### 6.3 Final values (non-streaming)

- Bytes are decoded to UTF-8 per run of text between markers; invalid bytes become U+FFFD.
- reasoning: trailing whitespace removed (`rstrip`); empty -> none.
- content: if any tool call was parsed, whitespace stripped on both ends; empty -> none. Without calls: as is.
- name: whitespace stripped. Not checked against the declared tools (vLLM does not either); an empty name is
  reported as `""`.
- arguments: stripped; empty -> `"{}"`; otherwise the first complete JSON value (Python `raw_decode` semantics:
  from the first character, which must start a JSON value) and nothing after it; if it does not parse, the stripped
  raw text.
- finish_reason: `length` when cut by the token limit (even with calls); otherwise `tool_calls` when at least one
  call was parsed, else `stop`.
- call ids: generated by the server. vLLM makes 9 random characters from `[a-zA-Z0-9]` and Mistral clients check
  "alphanumeric, length 9", so Nibbler should do the same. Ids are never fed back into the prompt, so their value
  does not affect the model.

### 6.4 Streaming

Same state machine, token by token (the markers are whole tokens, so there is no partial-marker hold-back as with
text tags):

- **Text bytes**: through a UTF-8 stream that holds back an incomplete character (Nibbler's `Utf8Stream`); flush it
  (with U+FFFD for leftovers) whenever a marker ends a text run.
- **reasoning**: hold back trailing whitespace; send it only when more non-whitespace reasoning follows; drop it when
  the reasoning ends. (vLLM: `strip_trailing_reasoning_whitespace`.)
- **content**: until the first non-whitespace character of content, hold whitespace back. If a tool call starts
  first, drop it; if non-whitespace content comes, send the held whitespace before it; at the end, send it.
  (vLLM: `drop_whitespace_only_content_before_tools`; once real content has been sent, nothing is stripped in
  streaming, while the non-streaming result strips both ends when calls exist.)
- **tool call**: emit the call start with the complete name when `[ARGS]` arrives (the name is final then); then the
  argument text as deltas. vLLM streams raw argument deltas, including anything after the JSON. Better for Nibbler:
  skip leading whitespace, track JSON nesting and strings, and stop sending after the first value is complete, so
  the streamed text equals the non-streaming `arguments`. A call ends at the next `[TOOL_CALLS]` or at the end.
- Nibbler's `Event` kinds map directly: reasoning text -> `reasoning`, content -> `content`, `[TOOL_CALLS]`+name ->
  `tool_start`, argument text -> `tool_args`, next call / end -> `tool_end`, `</s>` or limit -> `end`.

### 6.5 Thinking budget

The reply is in thinking from id 34 until id 35 (or until `[TOOL_CALLS]`). A thinking budget therefore starts
counting at id 34, not at the first token, and is enforced by forcing id 35 `[/THINK]`. If the model never writes
34, there is nothing to cut.

### 6.6 tool_choice and parallel_tool_calls

Not in the prompt. vLLM applies a grammar (llguidance, built by mistral-common's grammar factory) to **every**
reply of a v11+ Mistral model when grammar support is available (it is in the fork's setup), plain chat included: `auto` allows `think? (content | content? calls)`, `required`
and a named tool `think? calls` (named: only that tool), `none` `think? content`; `calls` is one call, or one or more
when `parallel_tool_calls` is true; `call = [TOOL_CALLS] ws? name [ARGS] ws? json ws?` with `ws` 1-8 spaces, tabs or
newlines, the names and argument JSON restricted to the declared tools; `think = [THINK] text [/THINK]`; text is
ordinary tokens only. With a JSON response format a JSON value (optionally after a think block) is allowed too.
So under vLLM the model never writes a stray special token, a second think block, or text after a call. Nibbler
samples without a grammar, so the parser of 6.2 must tolerate those cases. The important part of tool_choice can be
had with token bans, without a grammar engine:

- `none`: ban id 9 `[TOOL_CALLS]` (the tools may still be shown in the prompt).
- `required`: ban id 2 `</s>` until one call has started.
- a named tool: ban `</s>` until a call has started; after `[TOOL_CALLS]`, force the name's tokens and `[ARGS]`.
- `parallel_tool_calls: false`: after one call's JSON is complete, ban id 9 (or end the reply at the next 9).

These are suggestions, not measured.

## 7. Worked examples

From `tools/chat_examples.json` (computed by `tools/chat_ref.py`). `S` = special token, `D` = text tokenized on its
own. The replies are written by hand to show the format; they are not model output.

### 7.1 single user turn, default effort

Request:

```json
{
 "messages": [
  {"role": "user", "content": "How many primes are there below 100?"}
 ]
}
```

Prompt as text:

```
<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]How many primes are there below 100?[/INST]
```

| | piece | ids |
| --- | --- | --- |
| S | `<s>` | 1 |
| S | `[MODEL_SETTINGS]` | 36 |
| D | `"{\"reasoning_effort\": \"high\"}"` | 3745 69242 1322 7435 1719 1449 1557 1418 34037 23665 |
| S | `[/MODEL_SETTINGS]` | 37 |
| S | `[INST]` | 3 |
| D | `"How many primes are there below 100?"` | 14137 5750 63427 1907 3223 10337 1032 2270 1063 |
| S | `[/INST]` | 4 |

All 24 prompt ids:

```
1 36 3745 69242 1322 7435 1719 1449 1557 1418 34037 23665 37 3 14137 5750 63427 1907 3223 10337 1032 2270 1063 4
```

Reply (hand-written):

```
[THINK]Count them: 2, 3, 5, 7, ... there are 25.[/THINK]There are 25 primes below 100.</s>
```

Reply ids:

```
34 6957 4360 1058 1032 1050 1044 1032 1051 1044 1032 1053 1044 1032 1055 1044 3278 3223 1907 1032 1964 1046 35 14570 1907 1032 1964 63427 10337 1032 2270 1046 2
```

Parsed:

```json
{"reasoning": "Count them: 2, 3, 5, 7, ... there are 25.", "content": "There are 25 primes below 100.", "tool_calls": [], "finish_reason": "stop"}
```

### 7.2 system prompt, low effort, no thinking in the reply

Request:

```json
{
 "messages": [
  {"role": "system", "content": "You are a terse assistant."},
  {"role": "user", "content": "Say hi."}
 ],
 "reasoning_effort": "low"
}
```

Prompt as text:

```
<s>[SYSTEM_PROMPT]You are a terse assistant.[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]Say hi.[/INST]
```

| | piece | ids |
| --- | --- | --- |
| S | `<s>` | 1 |
| S | `[SYSTEM_PROMPT]` | 17 |
| D | `"You are a terse assistant."` | 8683 1907 1263 1265 14716 23605 1046 |
| S | `[/SYSTEM_PROMPT]` | 18 |
| S | `[MODEL_SETTINGS]` | 36 |
| D | `"{\"reasoning_effort\": \"low\"}"` | 3745 69242 1322 7435 1719 1449 1557 1418 2358 23665 |
| S | `[/MODEL_SETTINGS]` | 37 |
| S | `[INST]` | 3 |
| D | `"Say hi."` | 83906 8892 1046 |
| S | `[/INST]` | 4 |

All 27 prompt ids:

```
1 17 8683 1907 1263 1265 14716 23605 1046 18 36 3745 69242 1322 7435 1719 1449 1557 1418 2358 23665 37 3 83906 8892 1046 4
```

Reply (hand-written):

```
Hi.</s>
```

Reply ids:

```
25415 1046 2
```

Parsed:

```json
{"reasoning": null, "content": "Hi.", "tool_calls": [], "finish_reason": "stop"}
```

### 7.3 multi-turn, past thinking sent back as reasoning_content

Request:

```json
{
 "messages": [
  {"role": "user", "content": "What is 2+2?"},
  {"role": "assistant", "reasoning_content": "Simple sum.", "content": "4"},
  {"role": "user", "content": "And times 3?"}
 ],
 "reasoning_effort": "max"
}
```

Prompt as text:

```
<s>[MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS][INST]What is 2+2?[/INST][THINK]Simple sum.[/THINK]4</s>[INST]And times 3?[/INST]
```

| | piece | ids |
| --- | --- | --- |
| S | `<s>` | 1 |
| S | `[MODEL_SETTINGS]` | 36 |
| D | `"{\"reasoning_effort\": \"max\"}"` | 3745 69242 1322 7435 1719 1449 1557 1418 5332 23665 |
| S | `[/MODEL_SETTINGS]` | 37 |
| S | `[INST]` | 3 |
| D | `"What is 2+2?"` | 14603 1460 1032 1050 1043 1050 1063 |
| S | `[/INST]` | 4 |
| S | `[THINK]` | 34 |
| D | `"Simple sum."` | 35687 4592 1046 |
| S | `[/THINK]` | 35 |
| D | `"4"` | 1052 |
| S | `</s>` | 2 |
| S | `[INST]` | 3 |
| D | `"And times 3?"` | 6890 9314 1032 1051 1063 |
| S | `[/INST]` | 4 |

All 36 prompt ids:

```
1 36 3745 69242 1322 7435 1719 1449 1557 1418 5332 23665 37 3 14603 1460 1032 1050 1043 1050 1063 4 34 35687 4592 1046 35 1052 2 3 6890 9314 1032 1051 1063 4
```

### 7.4 tools: call, result, final answer

Request:

```json
{
 "messages": [
  {"role": "user", "content": "Weather in Paris?"},
  {"role": "assistant", "content": null, "reasoning_content": "Use the tool.", "tool_calls": [{"id": "call_abcdef123", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]},
  {"role": "tool", "tool_call_id": "call_abcdef123", "content": "Sunny, 22°C"}
 ],
 "tools": [
  {"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
 ]
}
```

Prompt as text:

```
<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Weather in Paris?[/INST][THINK]Use the tool.[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}</s>[TOOL_RESULTS]Sunny, 22°C[/TOOL_RESULTS]
```

| | piece | ids |
| --- | --- | --- |
| S | `<s>` | 1 |
| S | `[AVAILABLE_TOOLS]` | 5 |
| D | `"[{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get the current weather for a city.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}]"` | 1091 3745 4999 1557 1418 3980 1588 1418 3980 1557 6333 2061 1557 1418 1751 1095 45333 1588 1418 8490 1557 1418 4180 1327 4606 29317 1476 1263 11205 11069 1418 27766 1557 6333 4999 1557 1418 6692 1588 1418 58455 1557 6333 27348 1557 6333 4999 1557 1418 3711 23665 2424 1418 21036 1557 10003 27348 6230 3500 11686 |
| S | `[/AVAILABLE_TOOLS]` | 6 |
| S | `[MODEL_SETTINGS]` | 36 |
| D | `"{\"reasoning_effort\": \"high\"}"` | 3745 69242 1322 7435 1719 1449 1557 1418 34037 23665 |
| S | `[/MODEL_SETTINGS]` | 37 |
| S | `[INST]` | 3 |
| D | `"Weather in Paris?"` | 54892 1320 13125 1063 |
| S | `[/INST]` | 4 |
| S | `[THINK]` | 34 |
| D | `"Use the tool."` | 17379 1327 6689 1046 |
| S | `[/THINK]` | 35 |
| S | `[TOOL_CALLS]` | 9 |
| D | `"get_weather"` | 1751 1095 45333 |
| S | `[ARGS]` | 32 |
| D | `"{\"city\": \"Paris\"}"` | 3745 27348 1557 1418 65852 23665 |
| S | `</s>` | 2 |
| S | `[TOOL_RESULTS]` | 7 |
| D | `"Sunny, 22°C"` | 51182 7167 1044 1032 2251 21378 |
| S | `[/TOOL_RESULTS]` | 8 |

All 107 prompt ids:

```
1 5 1091 3745 4999 1557 1418 3980 1588 1418 3980 1557 6333 2061 1557 1418 1751 1095 45333 1588 1418 8490 1557 1418 4180 1327 4606 29317 1476 1263 11205 11069 1418 27766 1557 6333 4999 1557 1418 6692 1588 1418 58455 1557 6333 27348 1557 6333 4999 1557 1418 3711 23665 2424 1418 21036 1557 10003 27348 6230 3500 11686 6 36 3745 69242 1322 7435 1719 1449 1557 1418 34037 23665 37 3 54892 1320 13125 1063 4 34 17379 1327 6689 1046 35 9 1751 1095 45333 32 3745 27348 1557 1418 65852 23665 2 7 51182 7167 1044 1032 2251 21378 8
```

Reply (hand-written):

```
The weather in Paris is sunny, 22°C.</s>
```

Reply ids:

```
2599 29317 1320 13125 1460 153723 1044 1032 2251 21378 1046 2
```

Parsed:

```json
{"reasoning": null, "content": "The weather in Paris is sunny, 22°C.", "tool_calls": [], "finish_reason": "stop"}
```

### 7.5 two calls in one turn, results sent in the other order

Request:

```json
{
 "messages": [
  {"role": "system", "content": "Answer in English."},
  {"role": "user", "content": "Paris and Rome?"},
  {"role": "assistant", "content": "Checking both.", "tool_calls": [{"id": "aaaaaaaaa", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}, {"id": "bbbbbbbbb", "function": {"name": "get_weather", "arguments": "{\"city\": \"Rome\"}"}}]},
  {"role": "tool", "tool_call_id": "bbbbbbbbb", "content": "Rain"},
  {"role": "tool", "tool_call_id": "aaaaaaaaa", "content": "Sun"}
 ],
 "tools": [
  {"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
 ]
}
```

Prompt as text:

```
<s>[SYSTEM_PROMPT]Answer in English.[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Paris and Rome?[/INST]Checking both.[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}[TOOL_CALLS]get_weather[ARGS]{"city": "Rome"}</s>[TOOL_RESULTS]Sun[/TOOL_RESULTS][TOOL_RESULTS]Rain[/TOOL_RESULTS]
```

| | piece | ids |
| --- | --- | --- |
| S | `<s>` | 1 |
| S | `[SYSTEM_PROMPT]` | 17 |
| D | `"Answer in English."` | 22566 1320 12938 1046 |
| S | `[/SYSTEM_PROMPT]` | 18 |
| S | `[AVAILABLE_TOOLS]` | 5 |
| D | `"[{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get the current weather for a city.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}]"` | 1091 3745 4999 1557 1418 3980 1588 1418 3980 1557 6333 2061 1557 1418 1751 1095 45333 1588 1418 8490 1557 1418 4180 1327 4606 29317 1476 1263 11205 11069 1418 27766 1557 6333 4999 1557 1418 6692 1588 1418 58455 1557 6333 27348 1557 6333 4999 1557 1418 3711 23665 2424 1418 21036 1557 10003 27348 6230 3500 11686 |
| S | `[/AVAILABLE_TOOLS]` | 6 |
| S | `[MODEL_SETTINGS]` | 36 |
| D | `"{\"reasoning_effort\": \"high\"}"` | 3745 69242 1322 7435 1719 1449 1557 1418 34037 23665 |
| S | `[/MODEL_SETTINGS]` | 37 |
| S | `[INST]` | 3 |
| D | `"Paris and Rome?"` | 65852 1413 32709 1063 |
| S | `[/INST]` | 4 |
| D | `"Checking both."` | 142785 5582 1046 |
| S | `[TOOL_CALLS]` | 9 |
| D | `"get_weather"` | 1751 1095 45333 |
| S | `[ARGS]` | 32 |
| D | `"{\"city\": \"Paris\"}"` | 3745 27348 1557 1418 65852 23665 |
| S | `[TOOL_CALLS]` | 9 |
| D | `"get_weather"` | 1751 1095 45333 |
| S | `[ARGS]` | 32 |
| D | `"{\"city\": \"Rome\"}"` | 3745 27348 1557 1418 1082 2288 23665 |
| S | `</s>` | 2 |
| S | `[TOOL_RESULTS]` | 7 |
| D | `"Sun"` | 51182 |
| S | `[/TOOL_RESULTS]` | 8 |
| S | `[TOOL_RESULTS]` | 7 |
| D | `"Rain"` | 121796 |
| S | `[/TOOL_RESULTS]` | 8 |

All 120 prompt ids:

```
1 17 22566 1320 12938 1046 18 5 1091 3745 4999 1557 1418 3980 1588 1418 3980 1557 6333 2061 1557 1418 1751 1095 45333 1588 1418 8490 1557 1418 4180 1327 4606 29317 1476 1263 11205 11069 1418 27766 1557 6333 4999 1557 1418 6692 1588 1418 58455 1557 6333 27348 1557 6333 4999 1557 1418 3711 23665 2424 1418 21036 1557 10003 27348 6230 3500 11686 6 36 3745 69242 1322 7435 1719 1449 1557 1418 34037 23665 37 3 65852 1413 32709 1063 4 142785 5582 1046 9 1751 1095 45333 32 3745 27348 1557 1418 65852 23665 9 1751 1095 45333 32 3745 27348 1557 1418 1082 2288 23665 2 7 51182 8 7 121796 8
```

### 7.6 consecutive user messages merged, JSON response format

Request:

```json
{
 "messages": [
  {"role": "user", "content": "First part."},
  {"role": "user", "content": [{"type": "text", "text": "Second "}, {"type": "text", "text": "part."}]}
 ],
 "response_format": {"type": "json_object"}
}
```

Prompt as text:

```
<s>[MODEL_SETTINGS]{"json_schema": {"anyOf": [{"type": "object"}, {"type": "array"}]}, "reasoning_effort": "high"}[/MODEL_SETTINGS][INST]First part.

Second part.[/INST]
```

| | piece | ids |
| --- | --- | --- |
| S | `<s>` | 1 |
| S | `[MODEL_SETTINGS]` | 36 |
| D | `"{\"json_schema\": {\"anyOf\": [{\"type\": \"object\"}, {\"type\": \"array\"}]}, \"reasoning_effort\": \"high\"}"` | 3745 7928 90526 1557 6333 3146 5644 1557 80322 4999 1557 1418 6692 10274 6333 4999 1557 1418 4744 171811 2424 1418 69242 1322 7435 1719 1449 1557 1418 34037 23665 |
| S | `[/MODEL_SETTINGS]` | 37 |
| S | `[INST]` | 3 |
| D | `"First part.\n\nSecond part."` | 12826 2134 1369 17744 2134 1046 |
| S | `[/INST]` | 4 |

All 42 prompt ids:

```
1 36 3745 7928 90526 1557 6333 3146 5644 1557 80322 4999 1557 1418 6692 10274 6333 4999 1557 1418 4744 171811 2424 1418 69242 1322 7435 1719 1449 1557 1418 34037 23665 37 3 12826 2134 1369 17744 2134 1046 4
```

## 8. Parser cases

Reply ids -> parsed result by the rules of section 6 (non-streaming), from `tools/chat_examples.json` `"replies"`.
Special tokens are shown by name in the reply column.

| case | reply | ids | reasoning | content | tool calls | finish |
| --- | --- | --- | --- | --- | --- | --- |
| think, then a call | `"[THINK]Use the tool.[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}</s>"` | 34 17379 1327 6689 1046 35 9 1751 1095 45333 32 3745 27348 1557 1418 65852 23665 2 | `"Use the tool."` | - | `"get_weather"` `"{\"city\": \"Paris\"}"` | tool_calls |
| text, two calls | `"Checking both.[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Rome\"}</s>"` | 142785 5582 1046 9 1751 1095 45333 32 3745 27348 1557 1418 65852 23665 9 1751 1095 45333 32 3745 27348 1557 1418 1082 2288 23665 2 | - | `"Checking both."` | `"get_weather"` `"{\"city\": \"Paris\"}"`; `"get_weather"` `"{\"city\": \"Rome\"}"` | tool_calls |
| call straight from the thinking | `"[THINK]need data [TOOL_CALLS]get_weather[ARGS]{\"city\": \"Oslo\"} trailing</s>"` | 34 56362 2512 1032 9 1751 1095 45333 32 3745 27348 1557 1418 13508 1471 23665 103715 2 | `"need data"` | - | `"get_weather"` `"{\"city\": \"Oslo\"}"` | tool_calls |
| text around a think block | `"Before\n[THINK]r[/THINK]\nAfter</s>"` | 24063 1010 34 1114 35 1010 16355 2 | `"r"` | `"Before\n\nAfter"` | - | stop |
| stray end of thinking, [ARGS] outside a call | `"[/THINK]x [ARGS] y</s>"` | 35 1120 1032 32 1431 2 | - | `"x [ARGS] y"` | - | stop |
| name{args} without [ARGS] | `"[TOOL_CALLS]get_weather{\"city\": \"Nice\"}</s>"` | 9 1751 1095 45333 3745 27348 1557 1418 143906 23665 2 | - | - | `"get_weather"` `"{\"city\": \"Nice\"}"` | tool_calls |
| cut by the token limit | `"[THINK]long thought   "` | 34 11124 13145 1284 | `"long thought"` | - | - | length |
| marker text written as ordinary tokens | `"[TOOL_CALLS]get_weather[ARGS]{\"city\": \"X\"}</s>"` | 1091 6360 4450 91696 1083 1093 1751 1095 45333 1091 2471 19053 1093 3745 27348 1557 1418 1088 23665 2 | - | `"[TOOL_CALLS]get_weather[ARGS]{\"city\": \"X\"}"` | - | stop |

## 9. Differences between sources, and open points

1. **Default effort.** `tekken.json` (`default: "high"`), mistral-common, llama.cpp's template (`'high'`) and the
   model card ("High (default)") say `high`; the vLLM fork's README says "defaults to `"low"` when omitted". The
   vLLM fork encodes with mistral-common and the same kind of tekken.json, so the README is probably wrong, unless
   its checkpoint's tekken.json differs. This file follows tekken.json: `high`.
2. **How `low` behaves** (thinks briefly, or not at all) is undocumented; to be measured once the model runs.
3. **No id oracle.** No tiktoken or mistral-common was available on this machine, so every id here comes from
   `tools/tekken_ref.py` alone (its pre-split matches the regex module running the tekken.json pattern on 250,000
   texts; the merge rule is tiktoken's). First check once the model runs: the examples should get sensible replies,
   and `tools/tekken_tests.json` can be compared against any Mistral tokenizer when one is at hand.
4. **Marker text in plain tokens.** All parsers agree: markers are recognized by token id only, and other special
   tokens are dropped by id (vLLM's parser tests say so explicitly: marker or `</s>` spellings made of ordinary
   tokens stay text; the fork's Rust parser works on ids too). Parser case "marker text written as ordinary tokens"
   in section 8 shows the result.
5. **Streaming arguments**: vLLM streams raw deltas (possibly with trailing junk that the final value drops); 6.4
   suggests cutting at the end of the JSON value instead.
6. **Images** (`[IMG]` 10, `[IMG_BREAK]` 12, `[IMG_END]` 13; tekken.json `image`: patch 14, max 1540 px, spatial merge
   2) are left out. In v15 a message whose content is text parts followed by one image has that image moved
   before the text.
7. **Grammar-constrained decoding** (tool names, argument schemas, response_format) as vLLM does it is not part of
   this spec; 6.6 lists cheap token bans instead.
8. vLLM shortens incoming call ids longer than 9 characters to their last 9. Irrelevant for the prompt (ids are not
   encoded), but two ids sharing their last 9 characters would make the tool results' sort ambiguous there.
