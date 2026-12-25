# src/chat - the Mistral 5 Nano chat format (tekken v15)

Library target `fp4_chat` (standard library only; links `fp4_json` and `fp4_text`). Two halves:

- **Encoder** (`chat.h`): an OpenAI-style chat request, parsed by `fp4_json`, becomes the exact prompt token ids as
  mistral-common's `InstructRequestNormalizerV15` and `InstructTokenizerV15` make them, cut into segments (every text
  tokenized on its own, control tokens by id), with the token range of every turn.
- **Parser** (`parser.h`): the model's reply, fed one token id at a time, becomes events: reasoning text, answer text,
  tool calls (start, argument pieces, end) and the end of the reply. Markers are single control tokens, recognised by
  id: `[THINK]` 34, `[/THINK]` 35, `[TOOL_CALLS]` 9, `[ARGS]` 32, `</s>` 2. `mend.h` is its last step for a call whose
  arguments a misplaced backslash broke.

The rules are `docs/nano/11-chat.md`; this file says what is built, what was chosen where the rules leave room, and
what the server must change. Tests: `tests/chat` (target `chat_tests`). Build: `build.cmd nanotext
src/json+src/text+src/chat+tests/chat`.

## Interface

The interface is the Qwen one, so `src/server` compiles unchanged (checked: `fp4_server` builds). Some fields stay
for that reason and do nothing now; they are marked.

`src/chat/chat.h`, namespace `fp4::chat`:

| What | Meaning |
|---|---|
| `Encoder(tok, EncoderOptions)` | One per server; thread-safe. Options: `default_effort` (high), `cache_bytes` (256 MB), `cache_min_bytes` (256); `late_system_as_user` has no effect (v15 keeps every system message as a system turn where it stands). |
| `encode(request, prompt, &error, EncodeOptions)` | `request` is the root object of the body. Fills `prompt`; `false` with one sentence for an HTTP 400 in `error`. `EncodeOptions::want_text` also fills `Prompt::text`; `add_generation_prompt` has no effect (the format has no assistant header: the prompt ends with `[/INST]` or `[/TOOL_RESULTS]`). |
| `Prompt` | `ids`; `turns` (message index or `kServerTurn` for `<s>` and for the tools-and-settings block, role, token range; an empty continued assistant message has an empty range); `segments` (token and byte range, `special` = one control token); `tools`; `text`; `effort`; `tool_choice`, `forced_tool`; `cached_bytes`. `thinking()` is always false: the prompt never ends inside an open `[THINK]`, the model opens it itself. `media`: one entry per picture, `token` its one `[IMG]` (the server widens it, media.h). |
| `effort_name(e)` | The model's word: `off` and `low` -> `"low"`, `high` -> `"high"`, `xhigh` -> `"max"`. |
| `Encoder::forced_opening(name)`, `forced_opening_ids(tok, name, out)` | For `tool_choice` required (one tool) or named: `"[TOOL_CALLS]name[ARGS]"` (ids 9, the name's text, 32), which the server feeds to the model and to the parser. An empty name gives `"[TOOL_CALLS]"`. |
| `cache_stats()`, `clear_cache()` | The segment cache: hits, misses, entries, bytes, evictions. |

`src/chat/parser.h`:

| What | Meaning |
|---|---|
| `Parser(tok)`, `reset(thinking, tools, unknown, think_calls)` | One per generation, reused. `thinking` is ignored (a reply always starts as answer text). `tools` must outlive the reply: their names decide what is a call, their schemas which broken arguments can be mended (below); valid arguments are JSON as the model writes them, whatever the schema says. `unknown` says which calls are text: `call` (the default) none; `name_like` one to a name not in `tools` that is no tool name at all (`tool_name_like`: letters, digits, `_`, `-`, `.`, at most 128); `text` every one to a name not in `tools`. A text call comes out as the text the model wrote, where it stood (answer or thinking), and is no call (the indices of later calls skip it). `think_calls` false: a `[TOOL_CALLS]` in the thinking is thinking text (tool_choice required or named: the call comes after it); so it is when no call could be one (no tools, `unknown` text). |
| `push(id, events)` | `events` is cleared and gets what the token produced; the views stay valid until the next call. Returns true on `</s>`. |
| `finish(reason, events)` | The reply ends without `</s>` (`length`, `cancelled`): flushes held bytes, closes an open call, sends `end`. |
| `Event` | `reasoning` / `content` (text), `tool_start` (text = the stripped name, sent when `[ARGS]` arrives), `tool_args` (the next piece of the arguments; all pieces joined equal `tool_end`'s text), `tool_end` (text = the arguments: the first complete JSON value as written, `{}` when empty; when they are no JSON, the mended text or the stripped text as written; sent as soon as the value is complete; `complete` false for a call cut by the cap, then `raw` = `"[TOOL_CALLS]name[ARGS]"` + the text written), `end` (`reason`). |
| `finish_reason()` | `"length"` when cut by the cap (even with calls); `"tool_calls"` when it ended on `</s>` after a call (a text call is none); else `"stop"`. Also `ended()`, `in_thinking()`, `calls_complete()`, `call_cut()`, `call_open()` (a call's arguments have begun and hold no complete JSON value yet). |
| `call_is_text(tok, tools, unknown, name)` | Lever 70: whether a call is text under `reset`'s `tools` and `unknown`, given the ids between its `[TOOL_CALLS]` and its `[ARGS]` (a parser of its own reads them); for the engine's call tracking (`RequestSpec::text_call`). |

`media.h` / `media.cpp` (widening Qwen's image pads) are unchanged and unused: tekken has no pad tokens, and the
encoder refuses image and video parts.

## How it works

**Reading the request.** `messages` (roles system / developer, user, assistant, tool); content as a string, a list
of parts (text, input_text, output_text; `thinking` parts with `closed` in assistant messages only; image and video
parts refused) or one part object. An assistant message's `reasoning_content` or `reasoning` becomes a closed
thinking part before its content (both present: they must agree). Tool calls: `function.name`, `function.arguments`
(a JSON string or a value; `null` / `""` -> `{}`; a string that does not parse is kept as a JSON string), `id`
optional. `tools` (wrapped or bare function objects; `description` and `parameters` filled with `""` / `{}`);
`tool_choice`; `response_format` (text, json_object, json_schema with its schema); the effort from
`reasoning_effort`, `reasoning.effort`, `chat_template_kwargs`, `enable_thinking`, `reasoning_budget` (11-chat.md
3.2 table; `none`, `minimal`, disabled thinking -> `low`; `medium` -> `high`; `xhigh` -> `max`).

**Normalizing.** Runs of one role become one message: user and assistant text joined with `"\n\n"` between messages,
assistant calls concatenated; system and tool messages stay one each; a run of tool results is stably sorted into
the order of the calls since the previous run (a repeated id ranks by its last call, as Python's dict keeps it; ids
not found last), through a map so 20,000 results cost 7 ms.

**The prompt.** `<s>`, then per message: system `[SYSTEM_PROMPT] text [/SYSTEM_PROMPT]`; before the first user
message the tools JSON in `[AVAILABLE_TOOLS]` and the settings JSON (`{"json_schema": ..., "reasoning_effort": ...}`,
sorted keys) in `[MODEL_SETTINGS]`; user `[INST] text [/INST]`; assistant parts (text, `[THINK] text [/THINK]`) then
calls `[TOOL_CALLS] name [ARGS] json` and `</s>` (left out for a continued message, whose plain-string text loses its
trailing spaces); tool `[TOOL_RESULTS] text [/TOOL_RESULTS]`. JSON is printed as Python's `json.dumps(...,
ensure_ascii=False)` prints it (`src/json`). Client text through a segment cache keyed by its bytes.

**The reply.** The state machine of 11-chat.md 6.2 on the marker ids (content, reasoning, name, args); a marker with
no transition is its name as text; other control tokens are dropped without cutting a character; a marker cuts an
unfinished character (U+FFFD). Trailing white space of reasoning and content is held until more text follows;
reasoning's is dropped at its end, content's when a call starts. Arguments: leading white space skipped, strings and
nesting tracked, the value checked with `src/json` when its last bracket closes; numbers and literals are held to the
end and cut as Python's `raw_decode` cuts them. Linear in the reply (hostile cases in the tests). A call that is text
(reset's `unknown`) is decided when its name is complete (at `[ARGS]`, at a `{` without it, or at the call's end): the
`[TOOL_CALLS]`, the name as written and its opener go out as text with the white space held before them, and the reply
goes on in the state it had before the `[TOOL_CALLS]` (the arguments are text there, a later `[TOOL_CALLS]` a new call).

**A misplaced backslash in the arguments** (`mend.h`, GitHub pull request #17). In a long string, a whole file say, the
model now and then writes a quote without its backslash, or a backslash before the quote that ends the string or a key.
The arguments are no JSON then, and the client has to refuse the call. A wrong mend would be worse: a call the client
runs with a cut or changed text. So the rule is: one possible reading, or the text as the model wrote it.

- *While the call streams.* The parser follows the quotes of a call to a tool that names its parameters
  (`parameters.properties` not empty). A quote that ends a member's string must have a `,` or `}` behind it, one that
  ends a key a `:`. At the first one that has neither, nothing more is sent (what went out before it is right in any
  case), and the call waits for its end. An escaped quote is held back only where the string could be meant to end at it
  (it would open a pair and stands behind a word) and only until the next character that is not white space shows that
  it goes on; an escaped quote in a key until the key's end.
- *At the call's end* (the next `[TOOL_CALLS]`, `</s>`, the server's cut after one call; not the cap or a cancel)
  `mend_quotes` reads the whole text once, as the tool's schema describes it. A quote ends its string before the last
  `}` of the call or before `, "name":` of a parameter the object may still get. If everything behind it is well-formed
  as written, that settles it; if not, the parameter must be a required one whose `, "name":` comes no second time.
  Every other quote is text and gets its backslash. The result goes out in one piece if it is JSON, has no parameter
  twice and has all the required ones.
- *In doubt, as written*: `"path": "say \"hi\", "text"` (a backslash too much, or the string's own quote missing?), a
  number before the quote (`27\"`: inches), a folder's last backslash (`C:\\tmp\"`), a parameter the tool does not have,
  a name of the tool's in a JSON text inside a string, quotes that do not pair up before the end, by their number or
  because the last one looks like an opening one (`"a 5\" pipe, \"new\", "path"`: the quote behind `new` is the
  partner of the one before it, and the string's own is missing).
- *Not mended*: strings in lists, tools without named parameters, tools the request does not offer, anything else that
  is wrong with the JSON, and a quote right before a `}` that closes the arguments' first bracket (`print("}")`): that
  is a complete JSON value for the parser, which ends the call there and drops the rest, as before.

Valid arguments go out byte for byte, complete at the same token; pieces that end in an escaped quote which could be the
last may come a few tokens later (of source files as arguments 0.3 % of the tokens, at most 8 bytes). The memory it
takes is the arguments' own (kept for `tool_end` anyway); nothing is allocated for a valid call. The look-ahead at the
end is limited to 32 bytes per byte of text (and 1 MB for any), so no text makes it slow. The conversation cache holds
what the model wrote: the next turn, which carries the mended call, is read again from the first mended quote on.

## Choices where Nibbler differs from mistral-common / vLLM

1. **Lenient validation**: no role-order checks, no `^[a-zA-Z0-9_-]{1,64}$` check on names, call ids optional, an
   assistant message with neither content nor calls is accepted, tool results are not counted against calls, a
   json_schema is not validated as Draft 7.
2. **A last assistant message is continued** even without `prefix: true` (mistral-common refuses it); with tool calls
   it is refused (they would stay unanswered).
3. **`tool_choice: "none"` takes the tools out of the prompt** (mistral-common leaves the prompt unchanged and vLLM
   enforces it with a grammar; without a grammar this is the only lever inside src/chat). The alternative, keeping the
   tools and banning id 9 while sampling, is the server's choice.
4. **Streaming leading white space**: with calls, content's leading white space is sent once real content follows,
   while the non-streaming value strips both ends (vLLM streams it the same way). 131 of the 3,000 generated replies
   show it; the tests compare with it stripped.
5. **Arguments**: Python's `json` accepts `NaN`, `Infinity` and lone surrogate escapes inside a value; `src/json` does
   not, so such a value comes out as the stripped raw text instead of the cut value. Not generated by the tests.
6. Pictures in user messages and tool results are one `[IMG]` each (a user turn or a tool result of text and then one
   picture puts the picture first, as mistral-common's `_maybe_put_image_first` orders both in v15); `expand_media` (media.h) widens each to gh rows of gw
   `[IMG]` and a break (`[IMG_BREAK]`, `[IMG_END]` after the last). Pictures in assistant or system messages and
   videos are refused.
7. **The server's wrap-up is a text of its own** (2026-12-21): past reasoning that ends with `kWrapUpText` (chat.h,
   the sentence the server writes when the thinking budget is spent) is tokenized as two texts, the model's part and
   the wrap-up, as the model saw them. mistral-common would tokenize it as one text, where `.` + `\n\n` becomes one id
   (`.\n\n`, 1369 instead of 1046 1266) and a reply sent back unchanged missed the conversation cache from there.

## Measurements

This machine, one pinned core, 2026-12-18 (`chat_tests speed`):

| What | Result |
|---|---|
| A 2 MB coding-agent conversation, 556,080 tokens, 2,223 segments | tokenizing the segments alone 22.1 ms; encode without cache 21.3 ms (no cost beyond tokenizing within noise); every segment cached 1.0 ms; resent with one more message 1.15 ms |
| 20,000 calls, results in reverse order | 7.4 ms |
| Parser | 5.9 M tokens/s on answer text, thinking and inside a call's JSON |
| Parser, a call that could be mended (2026-12-25) | as fast as any other: 5.2 M tokens/s inside its JSON, 5.2 M in a call to a tool without named parameters, 5.2 M before there was a mend (means of 8 runs each, the builds in turn, other programs running) |
| Broken arguments, 11 kinds built to make the look for a mend slow (quotes, names of parameters, brackets, keys and objects by the ten thousand) | linear: the reply and its mend together 0.02-0.2 us per token |
| Hostile replies (8 kinds: an object left open then white space, nesting never closed, escapes in an open string, no JSON then text, a name without `[ARGS]`, empty calls, white-space runs) | linear: 4x the tokens took 4x the time in every kind |

## Tests

`build\nanotext\bin\chat_tests.exe [model dir] [goldens] [encoder] [cases] [parser] [mend] [speed]` (about 9 s; model
dir default `NIBBLER_MODEL_DIR`, else `D:/Models/Mistral-5-Nano-95B-A7B-Preview`):

- **goldens**: the six worked examples of 11-chat.md section 7 (`tools/nano/chat_examples.json`): text, ids and every
  segment exact; their three replies and the eight parser cases as chat_ref parses them.
- **encoder**: effort spellings, tools and tool_choice, the forced opening, response formats, refused requests,
  continued messages, argument printing, result order with repeated ids, turns, the cache, 8 threads at once.
- **cases**: `tests/chat/cases.json`, written by `python -I tests/chat/gen_cases.py` (2 s) with
  `tools/nano/chat_ref.py`: 400 random requests (merged runs, past thinking in all three forms, calls with every kind
  of arguments, results out of order and with unknown ids, continued messages, tools, efforts, response formats) must
  give its text, ids and segments exactly; 3,000 random replies (stray markers, dropped control tokens, cut
  characters, broken and partial JSON, `name{`, text after `</s>`, cut by the cap) must stream to its parsed values,
  with every call's streamed pieces equal to its final arguments.
- **parser**: when tool_start and tool_end come, cut calls and `raw`, scalars as `raw_decode` reads them, held white
  space, characters and markers, the forced opening, reset; text calls (each `unknown` mode, white space before and
  after them, one in the thinking, the indices of the calls after one) and `think_calls`.
- **mend** (`mend_tests.cpp`): a table of arguments and what must come of them, with and without `[ARGS]`; what is sent
  when; the ends of a call (next call, server's cut, cap, cancel, every token); 20,000 random valid calls, byte for
  byte; 30,000 of random pieces, where what comes out must be the text as written, or JSON that differs from it in
  backslashes only; and about 5,000 calls per kind of mistake with this repository's sources as arguments, to four
  tools (`SEED=n`: other places). A result that is JSON with another content than the model meant fails the test; 25
  seeds had none. Of the calls with one backslash lost about 76 % come out right and 23 % as written, with every
  backslash of a string lost 80 and 19 %, with one too many before a string's last quote 74 and 26 %, in a key 87 and
  13 %; about 1 % of the first kind is cut at a `"}` as without the mend. For the tool with a path and a text, both
  required, 88 % of the calls with one backslash lost come out right, and more of most other kinds. A call whose string
  has lost its own last quote, alone or with a backslash, stays as written.
- **speed**: the table above; fails if encoding costs 10 ms beyond tokenizing, the parser falls below 2 M tokens/s,
  20,000 results take 0.5 s, or a hostile kind (broken arguments among them) grows faster than linear.

## What the server must change (src/server, not edited here)

- `generate.cpp:28-32`: `kImEnd` 248046 and `kEndOfText` 248044 -> `text::tekken::kEos` (2), the only end token;
  `kThinkEnd` 248069 -> `kThinkEnd` (35); `kImagePad` / `kVideoPad` have no counterpart.
- `generate.cpp:37`: `kWrapUp` ends in `</think>` -> `[/THINK]`.
- `generate.cpp:180-182`: refuses every `response_format` but text; the encoder now writes json_object and json_schema
  into the settings (a hint to the model; nothing enforces it).
- `generate.cpp:489, 497, 843`: the end-token checks -> id 2. `generate.cpp:557, 1086, 1352`: `kThinkEnd` -> 35.
- `generate.cpp:1272`: `prompt.thinking()` is now always false, so a forced call's opening is appended to the prompt
  (the model cannot think before a forced call) and no thinking plan is made. A thinking budget must start counting
  at id 34 in the reply and force 35 (11-chat.md 6.5); the engine's ThinkControl (`engine_api.h:60-69`) assumes the
  thinking starts at the first token.
- `generate.cpp:783`: call ids `"call_"` + 24 hex -> 9 characters of `[a-zA-Z0-9]` (Mistral clients check that).
- `generate.cpp:1297-1299`: raw prompts go through `encode_with_special` (fine with tekken names; no `<s>` is added);
  the pad check is dead.
- `server.cpp:397`: `eos_ids` [248046, 248044] -> [2]. `server.cpp:38`, `main.cpp:165`: `late_system_as_user` does nothing.
- `engine_api.h:60, 65, 74, 91`: Qwen ids in the contract's comments. `fake_engine.cpp:26-29, 77, 107, 284, 287, 340,
  362, 370, 406, 413, 478, 686`: Qwen ids (the server tests will need tekken ids).
- `tool_choice: "none"`: if the tools should stay in the prompt (mistral-common's behaviour), the encoder line that
  clears them goes and the server bans id 9 instead.

## Open points

- `tools/nano/chat_ref.py` is the only reference: written from the same reading of mistral-common. No request has
  been compared with mistral-common or vLLM itself.
- Whether the model thinks at `low`, and how it behaves without `[MODEL_SETTINGS]` (no user message), is not known.
- The cases do not cover Python-only JSON (NaN, lone surrogates) or arguments past the double range.
