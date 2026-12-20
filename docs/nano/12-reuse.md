# 12 Reuse: what of Nibbler's text and chat code carries over to Mistral 5 Nano

What `src/text` (tokenizer) and `src/chat` (prompt encoder, reply parser) can keep for Mistral 5 Nano, what must be
new, which hard-coded Qwen ids elsewhere must change, and how long it takes. Format rules: `10-tokenizer.md`,
`11-chat.md`. Read at Nibbler master d15ceb9 (2026-12-18).

Assumption, following AGENTS.md ("no portability layers"): the Mistral fork **replaces** the Qwen tokenizer and chat
format instead of carrying both behind a switch.

## 1. Summary

| Part | Keep | Change | New |
| --- | --- | --- | --- |
| BPE merge (`src/text/bpe.cpp`) | whole algorithm: whole-piece lookup, lowest-rank-leftmost merge, stack path <= 64 bytes, 4-ary heap above, word cache | slot packing (tokens up to 1024 bytes), id offset | - |
| Vocabulary hash (`tokenizer.cpp`, `hash.h`) | hash, open addressing | - | - |
| Loader (`tokenizer.cpp`) | base64 decoder, checks style | - | tekken.json reader, specials-first id layout |
| Pre-split (`split.h`, `unicode_tables.inc`, `gen_unicode_tables.py`) | two-stage table design, ASCII fast path, the generator's cross-checks | - | 8-class table, new scanner for the tekken pattern |
| `encode_with_special`, special-name table | - | - | not needed (the chat encoder pushes control ids) |
| `Utf8Stream`, UTF-8 sanitizing (`utf8.cpp`) | as is | - | - |
| Encoder plumbing (`encoder.cpp`: `SegmentCache`, `Arena`, `Prompt`/`Turn`/`Segment`, `tokenize`, error sentences) | as is | - | - |
| Request reading (`read_request`, `read_message`, `read_calls`, `read_tools`, effort) | structure | rules (11-chat sections 3-4) | message-run normalization, tool-result sort, settings JSON |
| Rendering (`render`) | segment model | - | the v15 grammar (11-chat section 5), much shorter than Qwen's |
| Reply parser (`parser.cpp`) | `Event`/`EndReason` API, `finish()`, `finish_reason()`, `in_thinking()` | - | new state machine (4 states, 5 ids), JSON-args streaming |
| `schema.cpp`, XML parameter parsing, `CodeTracker` | - | - | dropped (Mistral writes arguments as JSON) |
| `pytext.h` | `is_space`, strip helpers (Python `str.strip` semantics) | - | - |
| `src/json` | parse (keeps key order, big integers as digits), `dump()` = Python `json.dumps` | use with `ensure_ascii = false` | - |
| Images (`media.cpp`) | - | - | Pixtral placeholders, later |
| Engine/server ids (section 4) | - | ~15 constants, thinking-budget start | - |

## 2. src/text

### 2.1 Keeps

- **BPE.** Mistral's merge is tiktoken's, as Nibbler's: if the whole piece is a token, take it; else merge the
  adjacent pair with the lowest rank, leftmost on ties, until no pair is a token. `merge_short`, `merge_long` and the
  per-thread word cache need no change in logic.
- **Ids can stand in for ranks.** Every base token's id is its rank + 1000, so comparing ids orders pairs exactly as
  comparing ranks. The slot table can store final ids and `byte_rank_[b]` becomes `1000 + b` (bytes are ranks
  0..255 in order); the merge code then never adds the offset.
- **Hashing, `Utf8Stream`, sanitizing.** Nibbler reads invalid UTF-8 as U+FFFD per maximal invalid subpart;
  mistral-common only ever sees valid Python strings, so for valid input the two agree and invalid input has no
  reference to disagree with.

### 2.2 Changes

- **Slot packing.** `Slot::info = rank | length << 24` holds 8 bits of length; tekken has 11 tokens longer than
  255 bytes (runs of spaces up to 1024 bytes, `10-tokenizer.md` section 3). Ids need 18 bits (< 262,144), lengths
  11 bits: pack `id | length << 18`, or store the length beside the tag. `max_token_bytes()` becomes 1024; the
  whole-piece lookup and the `b - a > max_len_` cut-offs in `bpe.cpp` already use it.
- **Id layout.** Qwen puts base tokens first (0..248043) and specials after; Mistral puts specials first (0..999)
  and base tokens after (1000..262143). `is_special(id)` becomes `id < 1000`, `base_tokens()` and `vocab_size()`
  change meaning, `offset_`/`blob_` index by id as before (specials' blob entries: their names).
- **Loader.** Read `tekken.json` (33.5 MB) with `src/json`: check `config.pattern` byte for byte against the pattern
  the scanner implements (refuse anything else), `default_vocab_size` 262,144, `default_num_special_tokens` 1000;
  `vocab` entries (rank, base64 `token_bytes`; `token_str` unused), only the first `262144 - 1000` ranks; the 1000
  `special_tokens` (rank, `token_str`). Check contiguous ranks, no duplicate bytes, bytes 0..255 at ranks 0..255.
  The special names are `[...]`, `<s>`, `<SPECIAL_n>`: the current "every special is `<...>` with one `>`" check
  must go. Load time of a 33.5 MB parse is not measured; expected tens of milliseconds.
- **Pre-split.** A new scanner for the tekken pattern (`10-tokenizer.md` section 4, rules A1-A8). What differs from
  Qwen's: case-aware words (upper run then lower run, `Lm`/`Lo`/marks on both sides), no contractions (`'s` etc.),
  digits in groups of three aligned from the right (`1234567` -> `1`, `234`, `567`: count the digit run, the first
  group takes `len % 3` or 3), punctuation runs that swallow following `\r`, `\n`, `/`, and the Qwen-style space
  rules. The table generator gets 8 classes (U = Lu/Lt, l = Ll, B = Lm/Lo, M = marks, N = numbers, R = `\r`/`\n`,
  W = other White_Space, O = other) instead of 5; same two-stage layout, same `regex`-module source of truth and
  `unicodedata` cross-check.
- **`encode_with_special`.** Not needed: mistral-common never turns text into special tokens, and the chat encoder
  inserts control ids itself. Drop it with its name table, keep a `special_id(name)` lookup for tests and tools.

### 2.3 Tests

- Goldens: `tools/tekken_tests.json` (32 strings with pieces and ids, from `tools/tekken_ref.py`).
- Property test of the scanner: `tools/tekken_ref.py --check` compares the hand scanner with the `regex` module
  running tekken.json's pattern (250,032 texts, 0 differences); the same generator can write a case file that the
  C++ test reads, as `tests/text` does for Qwen today.
- `tests/text/speed.cpp` carries over unchanged (other text, same measurements).

## 3. src/chat

### 3.1 Keeps

- The encoder's shape fits v15 exactly: mistral-common also tokenizes every piece of a conversation on its own
  (each text, each JSON, each name), so `Segment`s, the `SegmentCache` keyed by the piece's bytes, the `Arena`, the
  `Prompt`/`Turn` bookkeeping and the per-thread `Scratch` stay. Fixed parts are now single control ids instead of
  precomputed text segments.
- `src/json` `dump()` with `ensure_ascii = false` writes the tools JSON, the settings JSON and re-dumped tool-call
  arguments exactly as Python's `json.dumps` (separators `", "`/`": "`, key order kept, floats as `repr`).
- `src/server/dialects.cpp` (Anthropic Messages and Responses -> chat request) stays; check that thinking blocks
  become `reasoning_content` and that `tool_result` blocks become tool messages (11-chat section 5.1).
- `src/server/tool_order.cpp` (keeps the tool list in a remembered order so the prompt stays the same) is still
  worth it: the tools JSON sits near the start of the prompt.

### 3.2 New or rewritten

- **Request rules** (11-chat sections 3-4): effort mapping to low/high/max (no "off"), `response_format` ->
  `json_schema`, tool shape with `description` "" and `parameters` {} defaults, runs of messages merged (user text
  joined with `"\n\n"`, assistant content and calls merged), system messages kept separate and in place,
  `reasoning_content`/`reasoning` -> a leading closed think part, tool results sorted into call order, arguments
  normalized through `json.loads`/`json.dumps`, the validation errors of 11-chat 3.5.
- **Render**: `<s>`, then per message the v15 segments; tools and settings before the first user message; no
  generation prompt (the prompt simply ends). `kServerTurn` and `kGenerationPrompt` lose their meaning;
  `preserve_thinking` is always true (Mistral keeps every thinking block the client sends);
  `late_system_as_user` goes.
- **`forced_opening(name)`** returns ids, not text: `[9] + text(name) + [32]` (the markers are ids).
- **Parser**: the table of 11-chat 6.2 on ids 34, 35, 9, 32, 2; reasoning trailing-whitespace hold-back; content
  whitespace hold-back before calls; argument text streamed and cut after the first complete JSON value (depth and
  string tracking, about 40 lines). `reset(thinking, tools)` always starts in content (the prompt never opens a
  think block); `in_thinking()` becomes true at id 34. `tool_end`'s text is the first JSON value as written (the
  model writes `json.dumps` spacing already), not a re-dump. Everything about XML bodies, parameter typing by schema
  (`schema.cpp`) and `CodeTracker` goes: the parser shrinks from about 840 + 255 lines to an estimated 300.
- **Images** (`media.cpp`): Mistral's image layout (`[IMG]` per patch, `[IMG_BREAK]` per row, `[IMG_END]`) is a
  separate task.

### 3.3 Tests

- Prompt goldens: the 6 examples of `tools/chat_examples.json` (`"prompts"`: request, text, segments, ids).
- Parser goldens: its 8 `"replies"` cases (ids -> reasoning, content, calls, finish).
- More cases are cheap: add to `EXAMPLES` / `PARSE_CASES` in `tools/chat_ref.py` and rerun
  (`python -I tools/chat_ref.py --examples tools/chat_examples.json`).

## 4. Hard-coded Qwen ids outside src/text and src/chat

| File | Now | For Mistral |
| --- | --- | --- |
| `src/engine/core.h` | `kVocab 248320`, `kEndOfTurn 248046`, `kEndOfText 248044` | vocab 262,144; one end token `</s>` = 2 |
| `src/engine/kernels.cu:277` | stops on 248046 or 248044 | stop on 2 |
| `src/engine/generate.cpp`, `generate.h` | thinking budget: thinking from the start until `</think>` 248069 | thinking from `[THINK]` 34 until `[/THINK]` 35; force 35 to cut (11-chat 6.5) |
| `src/server/engine_api.h` | `close`: a bare `</think>` instead of an end token inside thinking; `stop_ids` besides 248046/248044 | `[/THINK]` 35; end token 2 |
| `src/server/generate.cpp`, `fake_engine.cpp` | `kImEnd`, `kEndOfText`, `kThink 248068`, `kThinkEnd` | 2, 34, 35 |
| `src/server/server.cpp:397` | `eos_ids` [248046, 248044] | [2] |
| `src/engine/batch.cpp` | `kImStart 248045` | a Mistral id (BOS 1 or `[INST]` 3, depending on what it marks) |
| `src/engine/core.cpp:4073`, `run.cpp` usage text | warm-up ids 248045, 846, 198, 9419 | any short Mistral prompt, e.g. 1, 3, ... |
| `src/kern/head/head.h`, `src/kern/hc/hc.h` | `248320 x 2048` | `262144 x 3072` (`06-embed-head.md`) |
| `src/kern/draft/draft.h` | DFlash drafter, `kDraftAdded0 248044` | Qwen's drafter does not apply; Mistral ships its own multi-token prediction (vLLM README: 3 speculative tokens built in) |
| `src/kern/ple/ple.h` | `kEos 248044` | model-specific, see the model spec |

## 5. Effort

Focused work-days for one developer or agent, tests included:

| Piece | Days |
| --- | --- |
| Tokenizer: tekken.json loader, id layout, slot packing | 0.5 |
| Pre-split scanner and 8-class Unicode table | 1-1.5 |
| Tokenizer tests (goldens, scanner property test, speed) | 1 |
| Chat encoder: request rules, normalization, render | 1.5-2 |
| Reply parser (state machine, streaming, JSON-args cut) | 1 |
| Chat tests (goldens from chat_examples.json, edge cases) | 1 |
| Engine/server ids, thinking-budget start at id 34 | 0.5-1 |
| **Total** | **6.5-8** |

Not included: images, grammar-constrained decoding (11-chat 6.6 suggests token bans instead), and checking the ids
against a real Mistral tokenizer (none is on this machine; `tools/tekken_tests.json` is ready for it).
