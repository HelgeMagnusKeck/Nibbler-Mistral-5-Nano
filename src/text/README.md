# src/text - the Mistral 5 Nano tokenizer (tekken v15)

Library target `fp4_text` (standard library, Win32 and `fp4_json`). It turns text into Mistral 5 Nano's token ids
exactly as mistral-common's tekken tokenizer does (tiktoken-style merging with the vocabulary and pre-split pattern of
`tekken.json`, 1,000 special tokens below the byte tokens), turns ids back into bytes, and turns a stream of generated
ids into valid UTF-8 text. The rule is `docs/nano/10-tokenizer.md`; this file says how it is built and checked.
Tests: `tests/text` (target `text_tests`). Build: `build.cmd nanotext src/json+src/text+tests/text`.

## Interface

`src/text/tokenizer.h`, namespace `fp4::text`, `using TokenId = std::int32_t`. The interface is the one the Qwen
tokenizer had, so the server compiles unchanged; only the numbers and names differ.

| What | Meaning |
|---|---|
| `Tokenizer::load(model_dir, &error)` | Reads `tekken.json` from the model folder. `false` with a reason if it is missing or not as expected (version other than `v15`, a pattern other than the one `split.h` implements, a vocabulary other than 262,144 with 1,000 special tokens, a bad base64 token, a repeated token, a missing single byte, a special name that is not `<...>` or `[...]`, a named control token at another id). About 43 ms. After it the object is immutable: share one between all threads. |
| `encode(text, out)` | Appends the ids of `text`. Control-token names (`[INST]`, `</s>`, ...) are ordinary text here: this is how the chat format reads everything a client or the model wrote. Never produces an id below 1000. |
| `encode_with_special(text, out)` | The same, but each occurrence of a special token's name becomes that token (names are `<...>` or `[...]`), and the text between two of them is encoded as a whole text. For tests, raw prompts and the server's fixed openings. |
| `special_id(name)` | The id of a special token by its name, or -1. |
| `is_special(id)` | `id` is in 0 .. 999. |
| `token_bytes(id)` | The bytes of a base token or the name of a special token; empty outside the vocabulary. |
| `decode(ids, out)` | Appends the bytes of all ids (special tokens as their names); `false` if an id was outside the vocabulary. |
| `Utf8Stream(tok)` | `push(id, out)` / `push_bytes(bytes, out)` append only complete UTF-8 characters and hold back up to 3 bytes of an unfinished one; `finish(out)` ends the stream; never-valid bytes become U+FFFD, as Python's `decode("utf-8", "replace")`. |
| `base_tokens()`, `special_tokens()`, `vocab_size()`, `max_token_bytes()` | 261,144, 1,000, 262,144, 1,024. |
| `text::tekken::k...` | The control ids the chat format and the engine name: `kBos` 1, `kEos` 2, `kInst` 3 / `kInstEnd` 4, `kTools` 5 / `kToolsEnd` 6, `kToolResults` 7 / `kToolResultsEnd` 8, `kToolCalls` 9, `kSystem` 17 / `kSystemEnd` 18, `kArgs` 32, `kCallId` 33, `kThink` 34 / `kThinkEnd` 35, `kSettings` 36 / `kSettingsEnd` 37. `load` checks each against the file. |

Invalid UTF-8 in `encode` is first replaced (one U+FFFD per maximal invalid subpart, as Python's `errors="replace"`),
as before. `src/text/utf8.h` is unchanged.

## Design

1. Load: `src/json` parses `tekken.json`; every base64 token is decoded into
   one byte blob with an offset table; an open-addressing hash table (load factor below one half, 8-byte slots:
   a 32-bit hash tag and `id | length << 18`) maps bytes to id. Ids stand in for ranks everywhere (id = rank + 1000
   keeps the order), so merging never adds the offset. Only the first 261,144 of the file's vocabulary entries are
   used (`default_vocab_size` minus the special tokens), as mistral-common does.
2. Special tokens: the file's list in order (ranks 0 .. 27), the rest filled with `<SPECIAL_n>` as mistral-common
   fills them. `encode_with_special` looks at each `<` and `[`, finds the first closing character after it and asks a
   small hash table; this is exact because no name contains its closing character twice.
3. Pre-split (`split.h`): the pattern written as a hand-made scanner over 8 character classes (10-tokenizer.md
   section 4, rules A1-A8). The case-aware word rule backtracks at most over one word; digit groups are cut from the
   right, with the end of the current digit run remembered so a long run stays linear. Classes come from an ASCII
   table or a two-stage Unicode table (8.7 KB + 29.6 KB, `gen_unicode_tables.py`).
4. Merge (`bpe.cpp`), unchanged from the Qwen tokenizer except for the id packing and the longer tokens: a piece that
   is a token is one lookup; up to 64 bytes tiktoken's own loop on the stack; longer pieces a 4-ary heap over a
   linked list (O(n log n)); a per-thread word cache for short pieces that needed merging. The 8-bit length field
   was widened (tokens up to 1,024 bytes: the longest is 1,024 spaces, id 129398).
5. Nothing allocates in the hot path except `out` growing; every loop is bounded by the input; no recursion.

## Measurements

This machine (N1X, MSVC Arm64, Release), speed runs pinned to one core of the fastest kind, 2026-12-18:

| What | Result |
|---|---|
| `load` | 42.8 ms best of 5, 54.5 ms the first time (file in the OS cache). The Qwen tokenizer took 8 ms; a binary form could save most of it once per server start (not done: the start also reads the weights). |
| `encode`, Basalt's 200 KB mixed text x10 | 100 MB/s, 33 M tokens/s |
| `encode`, this repository's code / documents | 81 / 83 MB/s, 25 / 26 M tokens/s |
| `encode` in a new thread (empty word cache) | 76 MB/s |
| Where the time goes | pre-split 64-78 % (the case-aware word rule and digit groups cost more than Qwen's pattern: Qwen's tokenizer encoded 160-230 MB/s), merging and lookups 20-35 %, UTF-8 check under 2 % |
| Long single pieces (hostile) | 1 MiB of one letter 120 ms, of spaces 140 ms, of 0xFF 272 ms (the slowest of 16 kinds) |
| `decode` | 430-1,000 MB/s |
| `Utf8Stream::push` | 10 ns per token |

## Tests

`build\nanotext\bin\text_tests.exe [model dir] [tekken] [reference] [properties] [speed]` (about 6 s; model dir
default `NIBBLER_MODEL_DIR`, else `D:/Models/Mistral-5-Nano-95B-A7B-Preview`):

- **tekken**: the 32 cases of `tools/nano/tekken_tests.json` (ids, pieces, decode), the single values of
  10-tokenizer.md, the named control ids, the 1,024-byte token, unreachable tokens, the id layout.
- **reference**: `tests/text/golden.bin`, written by `tests/text/make_golden.py` with `tools/nano/tekken_ref.py`
  (13,634 texts, 2.5 MB, 1.24 M tokens: this repository's sources and documents, prose in 24 scripts, digits and
  numbers, case runs, white-space runs, control-token names, invalid UTF-8, every 32nd code point, 8,000 random
  strings over the characters the pattern tells apart), both modes and decoding; 3,000 id sequences through
  `Utf8Stream` against Python; the class of all 1,114,112 code points against the `regex` module.
- **properties**: all 1,000 special tokens both ways, round trips of 3,000 random texts and byte strings, 2,000
  random-cut streams, 16 hostile 1 MiB texts (each under 5 s), 8 threads at once, loading errors.
- **speed**: the table above; fails below 10 MB/s.

`python -I tests/text/make_golden.py` writes `golden.bin` again (about 1.5 minutes). `python -I
src/text/gen_unicode_tables.py` writes `unicode_tables.inc` again and checks the `regex` module against `unicodedata`
(one allowed difference: U+0295 is Ll in Python 3.13's Unicode 15.1 and Lo in Unicode 16+, which moves it from the
lower to the both class).

## Open points

- No second oracle: every id is checked against `tekken_ref.py`, written from the same reading of mistral-common
  and the pattern. A comparison with mistral-common or llama.cpp's `tekken-num3` tokenizer on a few thousand texts
  is still to be done (10-tokenizer.md section 9).
- Unicode version: the tables follow the `regex` module (Unicode 17). If the training-time regex used an older
  version, recently assigned code points would split differently (U+0295 is one that changed category).
- Load takes 43 ms against Qwen's 8 ms (a 33.5 MB JSON file with base64 tokens; not broken down further).
