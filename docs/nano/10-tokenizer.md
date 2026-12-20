# 10 - Tokenizer (tekken.json, "v15")

Mistral 5 Nano's tokenizer, specified so that a C++ port gives the same ids as mistral-common's `Tekkenizer` (the
reference that vLLM uses with `--tokenizer-mode mistral`). Written from `D:\Models\Mistral-5-Nano-95B-A7B-Preview\tekken.json`
(33,528,416 bytes) and from reading mistral-common (`src/mistral_common/tokens/tokenizers/tekken.py`, main and tag
v2.0.0rc1, the version the vLLM fork requires) and llama.cpp's conversion for this model (PR 35028, merged
2026-12-17: `conversion/base.py`, `src/llama-vocab.cpp`). No code was copied; the rules below are in our words.

Checked with an independent Python implementation written from this text:
`tools\nano\tekken_ref.py` (hand-written pre-split, no regular expression; reads
only tekken.json). Its pre-split agrees with the `regex` module running the file's own pattern on 250,032 texts
(0 mismatches); every test string decodes back to itself. The test strings and their ids are in
`tools\nano\tekken_tests.json` (section 8). There is no second oracle for the ids
(no tiktoken, no mistral-common on this machine): the merge rule is tiktoken's, the same rule `src/text` already
implements and has checked against Basalt and Qwen's tokenizer.

## 1. The file

One JSON object with five members:

| Member | Content |
|---|---|
| `config` | `pattern` (the pre-split regex, section 4), `num_vocab_tokens` 262144, `default_vocab_size` 262144, `default_num_special_tokens` 1000, `version` "v15" |
| `vocab` | 261,144 objects `{rank, token_bytes, token_str}`, ranks 0 .. 261143 in file order. `token_bytes` is the token's bytes in standard padded base64; `token_str` is a display string (null-able in general, unused). |
| `special_tokens` | 1,000 objects `{rank, token_str, is_control}`, ranks 0 .. 999 in order (all 1,000 are listed; unnamed ones are `<SPECIAL_n>` with n = rank) |
| `image` | `image_patch_size` 14, `max_image_size` 1540, `spatial_merge_size` 2 (vision side, not used here) |
| `model_settings_builder` | `reasoning_effort`: enum `low` / `high` / `max`, `accepts_none` true, `default` "high"; `json_schema`: `accepts_none` false, default null (chat format, 11-chat.md) |

There is no merges list: like tiktoken, the ranks alone define the byte-pair merging (section 5). The model card calls
the tokenizer "n4-v6 (~262k vocabulary)"; the file itself says version "v15" (the instruct-format version that
mistral-common keys on).

How mistral-common reads it (tekken.py, `from_file` and `__init__`): the number of base tokens used is
`default_vocab_size - default_num_special_tokens` = 261,144 = all of `vocab` (a longer `vocab` would be cut to that
many); special tokens are filled up to `default_num_special_tokens` with `<SPECIAL_n>` if the file lists fewer
(this file lists all 1,000); base tokens 0 .. 255 must be the single bytes 0 .. 255 in order; byte strings and
special names must be unique. A C++ loader should check the same and refuse anything else (and also check that
`pattern` is exactly the string in section 4, since the scanner is hand-written for it).

## 2. Ids

| Ids | What |
|---|---|
| 0 .. 999 | special tokens (`special_tokens[i].rank == i`) |
| 1000 .. 262143 | base tokens: **id = rank + 1000**; byte b (0 .. 255) is id 1000 + b |

So the layout is the reverse of Qwen's (specials first, base tokens after), and single bytes are in byte order
(Qwen's byte 0x20 is id 220; here it is 1032). `params.json` `vocab_size` 262144 matches; the output head has 262,144
rows.

### Special tokens with a name

| Id | Text | is_control | Use |
|---|---|---|---|
| 0 | `<unk>` | yes | not used |
| 1 | `<s>` | yes | **BOS**: first token of every prompt |
| 2 | `</s>` | yes | **EOS**: ends every assistant turn; the model's stop token |
| 3, 4 | `[INST]`, `[/INST]` | yes | user turn |
| 5, 6 | `[AVAILABLE_TOOLS]`, `[/AVAILABLE_TOOLS]` | yes | tool definitions |
| 7, 8 | `[TOOL_RESULTS]`, `[/TOOL_RESULTS]` | yes | one tool result |
| 9 | `[TOOL_CALLS]` | yes | starts one tool call |
| 10 | `[IMG]` | yes | image patch (vision; `params.json` image_token_id 10) |
| 11 | `<pad>` | yes | padding |
| 12, 13 | `[IMG_BREAK]`, `[IMG_END]` | yes | image row break / end (params.json 12, 13) |
| 14, 15, 16 | `[PREFIX]`, `[MIDDLE]`, `[SUFFIX]` | yes | fill-in-the-middle (not used by chat) |
| 17, 18 | `[SYSTEM_PROMPT]`, `[/SYSTEM_PROMPT]` | yes | system message |
| 19 | `[TOOL_CONTENT]` | yes | older formats only (v7-v11); not written by v15 |
| 24, 25 | `[AUDIO]`, `[BEGIN_AUDIO]` | yes | audio (not used) |
| 32 | `[ARGS]` | yes | separates a call's name from its JSON arguments |
| 33 | `[CALL_ID]` | yes | v11 only; v15 never writes call ids |
| 34, 35 | `[THINK]`, `[/THINK]` | **no** | thinking block |
| 36, 37 | `[MODEL_SETTINGS]`, `[/MODEL_SETTINGS]` | yes | reasoning effort and response schema |

All other ids below 1000 are `<SPECIAL_n>` (n = id). `is_control` false for 34/35 only affects decoding policies in
some front ends (vLLM keeps them when skipping special tokens); for us every id < 1000 is a control token.

### BOS and EOS

- `Tekkenizer.encode(text, bos, eos)` adds BOS / EOS only when asked. The chat encoder (11-chat.md) writes BOS once
  at the very start and `</s>` after each finished assistant turn; text segments are always encoded with
  bos = eos = false. vLLM's raw-text path (`/v1/completions`, `add_special_tokens=True`) prepends BOS 1.
- Special tokens are **never** produced from text: mistral-common encodes every string with tiktoken's
  `encode_ordinary`, so `"[INST]"` in a user message is three ordinary tokens (1091 213975 1093) and `"</s>"` is
  1853 1115 1062. The chat encoder inserts control ids directly; there is no "encode with special tokens" mode.

## 3. Vocabulary facts that matter for the port (computed by `tekken_ref.py --vocab-stats`)

- Longest base token: **1,024 bytes**. 649 tokens are longer than 32 bytes, 58 longer than 64, 14 longer than 128,
  11 longer than 255. The long ones: runs of spaces (192, 256, 320, 384, 448, 512, 640, 704, 768, 896, 1024 spaces;
  ids 49869, 10054, 126985, 133712, 159029, 25275, 193292, 191796, 87736, 203176, 129398), runs of U+200B (192 and
  384 bytes; ids 127676, 228810) and one Thai phrase of 199 bytes (id 254063). `src/text` packs a token's length in
  8 bits and assumes 128 bytes at most: both must change (12-reuse.md).
- 2,468 base tokens are not valid UTF-8 on their own (pieces of multi-byte characters).
- Every base token of 2 or more bytes is produced by merging its own bytes by rank (0 exceptions; Qwen had 201). So
  the "whole piece is a token" shortcut of tiktoken (section 5) never changes a result here, but it is allowed and fast.
- Two tokens can never be produced from text because the pre-split always cuts them: id 33621 `"\n/"` and id 13999
  `"\n//"` (a newline is never followed by `/` within one piece).

## 4. Pre-split

The text is first cut into pieces with this pattern (tekken.json `config.pattern`, shown without JSON escaping):

```
[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

tiktoken applies it with Rust's `fancy-regex`: leftmost-first alternation, greedy quantifiers with backtracking, each
match starting where the previous one ended. Every character is matched by some alternative, so nothing is skipped
and the pieces concatenate to the text. It is the earlier tekken pattern (Mistral NeMo / v3 / v7 tekken) with the
single-digit rule `\p{N}` replaced by right-aligned groups of three digits; llama.cpp calls it pre-tokenizer
`tekken-num3` and detects it by the substring `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))`.

### Character classes

Each code point gets one class (Unicode general categories; `\s` = the White_Space property, which is also what the
`regex` module's `\s` matches - checked for all code points):

| Class | Code points | Pattern sets it belongs to |
|---|---|---|
| U | Lu, Lt | "upper" set `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]` |
| l | Ll | "lower" set `[\p{Ll}\p{Lm}\p{Lo}\p{M}]` |
| B | Lm, Lo | upper and lower sets (letters that are neither upper nor lower case: CJK, kana, Hangul, Arabic, Devanagari ...) |
| M | Mn, Mc, Me | upper and lower sets, **and** the prefix set `[^\r\n\p{L}\p{N}]`, **and** the punctuation set `[^\s\p{L}\p{N}]` |
| N | Nd, Nl, No | digits and other numbers (`²`, `½`, `٣`, `Ⅻ` ...) |
| R | U+000A, U+000D | white space, not in the prefix set |
| W | the other White_Space: U+0009, 000B, 000C, 0020, 0085, 00A0, 1680, 2000..200A, 2028, 2029, 202F, 205F, 3000 | white space, prefix set |
| O | everything else (punctuation, symbols, emoji, controls incl. U+001C..001F, format chars such as U+200D, private use, unassigned) | prefix set, punctuation set |

Prefix set P = {M, W, O}. Punctuation set Q = {M, O}. Upper set = {U, B, M}. Lower set = {l, B, M}.

Which Unicode version tiktoken's Rust regex used when the model was trained is not known; `tekken_ref.py` and
`src/text`'s tables use the `regex` module 2026.9.10 (Unicode 17). Code points assigned after Unicode 15/16 are rare
and are the only place a difference could show.

### The scanner (equivalent to the pattern; checked against it)

At position p with character c = text[p] (n = end of text), the piece is given by the first rule that applies:

**Word core** `core(q)`: let r be the end of the maximal run of upper-set characters (U, B, M) starting at q.
- If text[r] is class l: the match is [q, e) where e is the end of the maximal run of lower-set characters (l, B, M)
  starting at r.
- Else: let j be the last position in [q, r) whose class is B or M (a character that can also be "lower"). If there
  is one, the match is [q, j+1); otherwise core(q) fails.

(This is `U* Lw+` with backtracking: the upper run gives back characters until a lower-set character can start the
lower run.)

1. **A1** (`P? U* Lw+`): if c is in P and p+1 < n and core(p+1) succeeds with end e: piece [p, e).
   Else if core(p) succeeds with end e: piece [p, e). (core(p) can only succeed when c is U, B, M or l.)
2. **A2** (`P? U+ Lw*`): let q = p+1 if c is in P, else q = p. If text[q] is in the upper set: piece [p, r) where r
   is the end of the run of upper-set characters from q, extended by any following lower-set characters. (When A1
   failed this run is all U, so A2 gives "optional prefix + a run of capitals", e.g. `UPPER`, ` CASE`.)
3. **A3** (`\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))`): if c is N: let k be the length of the maximal run of N from p;
   the piece is the first `k mod 3` characters, or 3 if `k mod 3 == 0`. Numbers are cut into groups of three from the
   right: `1234567` -> `1` `234` `567`; `2026` -> `2` `026`; `12` -> `12`. (**A4** `\p{N}{1,2}` is never reached:
   A3 always matches at a number.)
4. **A5** (` ?[^\s\p{L}\p{N}]+[\r\n/]*`): if c is in Q, or c is U+0020 and text[p+1] is in Q: [the space,] the maximal
   run of Q characters, then the maximal run of characters from {`\r`, `\n`, `/`}. (Only U+0020 may be the leading
   space, not a tab or NBSP. `/` is itself in Q; the extra set matters after a newline: `"!\n/\n/x"` -> `"!\n/\n/"`.)
5. Otherwise c is white space (R or W). Let S be the maximal run of white space from p.
   - **A6** (`\s*[\r\n]+`): if S contains `\r` or `\n`: S up to and including its last `\r`/`\n`.
   - **A7** (`\s+(?!\S)`): else if S reaches the end of the text: all of S. Else if S has 2 or more characters: S
     without its last character (which then starts the next piece, usually through A1's prefix or A5's space).
   - **A8** (`\s+`): else (one white-space character before a non-space): that character alone.

Consequences (all in the test table): words split at case changes (`HelloWorld` -> `Hello` `World`;
`HTTPServer` is one piece because an upper run followed by a lower letter stays together; `getHTTPResponse` ->
`get` `HTTPResponse`); one leading non-letter joins a word (`" word"`, `"(x"`, `"\tif"`, `"\u00a0nbsp"`, `"'t"`); there
is no contraction rule (`don't` -> `don` `'t` happens through the prefix); a space before digits is its own piece
(`" 2026"` -> `" "` `"2"` `"026"`); punctuation runs keep their trailing newlines (`";\n"`, `"):\n"`, `" {\n"`);
emoji are class O (`" 👍🏽"` is one A5 piece).

Differences from Qwen's pattern (`src/text/split.h`): Qwen has the `(?i:'s|'t|...)` contractions, one letter class
`[\p{L}\p{M}]+` (no case split), single digits, `[\r\n]*` (no `/`) after punctuation, and its punctuation set
`[^\s\p{L}\p{M}\p{N}]` leaves marks out (here a mark after `!` stays in the punctuation piece). The white-space
rules (A6-A8) are the same as Qwen's rule 6.

## 5. Byte-pair merge (per piece)

Each piece's UTF-8 bytes become base tokens on their own (tiktoken's `encode_ordinary`, as `src/text` does for Qwen):

1. If the piece's bytes are a base token: that one token.
2. Otherwise start with one part per byte. Repeat: among all adjacent pairs of parts whose joined bytes are a base
   token, take the one with the lowest rank; on equal ranks (same bytes at several places) the leftmost; join it.
   Stop when no adjacent pair joins to a base token.
3. The ids are rank + 1000 of the parts, left to right.

The rank of a pair is the rank of the joined bytes, regardless of how the parts were made.

## 6. Encode

`encode(text) -> ids` (never adds BOS/EOS, never produces a special id):

1. The text is a sequence of code points. A request arrives as JSON; what a lone surrogate (`\ud800`) becomes is the
   JSON layer's business (tiktoken's Python wrapper turns it into U+FFFD). Invalid UTF-8 bytes in a C++ string: replace
   each maximal invalid subpart by U+FFFD (as `src/text` does) - this is what the reference sees after Python decoded
   the body with `errors="replace"`.
2. Pre-split (section 4), then merge each piece (section 5), concatenating the ids.

Known limit of the reference: tiktoken's Rust encoder can fail on pathological regex backtracking (mistral-common
turns that panic into a `ValueError`, i.e. an HTTP 400 in vLLM). A hand-written scanner has no such failure; it
should still bound the prompt size (long single pieces cost O(n log n) in the merge, see src/text README).

## 7. Decode

- Ids 1000 .. 262143: the bytes of base token id - 1000, concatenated. Text = those bytes decoded as UTF-8 with
  U+FFFD for invalid parts (Python's `errors="replace"`); streaming needs `Utf8Stream`'s hold-back of an unfinished
  character.
- Ids 0 .. 999: mistral-common's default policy IGNORE drops them; KEEP writes their name (`[THINK]`); RAISE errors.
  The reply parser (11-chat.md) acts on control ids before decoding, so text only ever sees base tokens.
- Ids outside 0 .. 262143: error.

## 8. Test strings

Computed by `python -I tools\tekken_ref.py --tests tools\tekken_tests.json` (ids without BOS). Text is shown as a JSON
string. Every case decodes back to its text.

| # | Text | Pieces | Ids |
|---|---|---|---|
| 1 | `"Hello, world!"` | `"Hello" "," " world" "!"` | 21424 1044 7451 1033 |
| 2 | `"Hello world"` | `"Hello" " world"` | 21424 7451 |
| 3 | `" leading space"` | `" leading" " space"` | 15784 9725 |
| 4 | `"HelloWorld HTTPServer getHTTPResponse iPhone"` | `"Hello" "World" " HTTPServer" " get" "HTTPResponse" " i" "Phone"` | 21424 25570 25318 11559 2210 30238 6416 1607 11320 |
| 5 | `"UPPER CASE TEXT"` | `"UPPER" " CASE" " TEXT"` | 8489 59869 101901 59400 |
| 6 | `"don't you're I'll we've"` | `"don" "'t" " you" "'re" " I" "'ll" " we" "'ve"` | 24576 3218 2072 9730 1408 9420 1793 11117 |
| 7 | `"1"` | `"1"` | 1049 |
| 8 | `"12"` | `"12"` | 1690 |
| 9 | `"123"` | `"123"` | 9768 |
| 10 | `"1234"` | `"1" "234"` | 1049 16557 |
| 11 | `"1234567"` | `"1" "234" "567"` | 1049 16557 28299 |
| 12 | `"Pi is 3.14159, year 2026, $1,234,567.89"` | `"Pi" " is" " " "3" "." "14" "159" "," " year" " " "2" "026" "," " $" "1" "," "234" "," "567" "." "89"` | 30284 1460 1032 1051 1046 1963 19286 1044 6280 1032 1050 11234 1044 1380 1049 1044 16557 1044 28299 1046 5784 |
| 13 | `"x²³ ½ ٣٤٥"` | `"x" "²³" " " "½" " " "٣٤٥"` | 1120 115474 1032 3445 1032 11081 141839 |
| 14 | `"int main() {\n    return 0;\n}\n"` | `"int" " main" "()" " {\n" "   " " return" " " "0" ";\n" "}\n"` | 1615 4271 1622 1503 1284 1919 1032 1048 1357 1869 |
| 15 | `"def f(x):\n\tif x:\n\t\treturn x  # comment\r\n"` | `"def" " f" "(x" "):\n" "\tif" " x" ":\n" "\t" "\treturn" " x" " " " #" " comment" "\r\n"` | 2884 1302 3978 3620 1009 1414 1875 1708 1009 1009 2928 1875 1032 2391 9295 1013 1010 |
| 16 | `"a  b   c    d"` | `"a" " " " b" "  " " c" "   " " d"` | 1097 1032 1308 1256 1274 1284 1261 |
| 17 | `"line one\n\n\nline two   \n  end  "` | `"line" " one" "\n\n\n" "line" " two" "   \n" " " " end" "  "` | 2585 2906 2733 2585 4195 127920 1032 3208 1256 |
| 18 | `"trailing spaces   "` | `"trailing" " spaces" "   "` | 12611 13896 32052 1284 |
| 19 | `"path/to/file.txt // comment\n/* block */"` | `"path" "/to" "/file" ".txt" " //" " comment" "\n" "/*" " block" " */"` | 8261 64119 62725 14734 1923 9295 1010 9759 7960 8405 |
| 20 | `"<think>[INST]not special[/INST]</s>"` | `"<think" ">[" "INST" "]not" " special" "[/" "INST" "]</" "s" ">"` | 1060 38275 97437 213975 1093 7014 7894 40002 213975 121084 1115 1062 |
| 21 | `"Grüße aus Köln – naïve café résumé"` | `"Grüße" " aus" " Köln" " –" " naïve" " café" " résumé"` | 6356 1554 10700 3870 66794 2303 191875 1651 37862 108958 |
| 22 | `"Привет, мир! Как дела?"` | `"Привет" "," " мир" "!" " Как" " дела" "?"` | 18705 3118 1891 1044 41964 1033 32465 87173 1063 |
| 23 | `"你好，世界。今天天气很好。"` | `"你好" "，世界" "。今天天气很好" "。"` | 93159 1756 41869 1362 45530 233466 77635 1362 |
| 24 | `"こんにちは、世界！カタカナ"` | `"こんにちは" "、世界" "！カタカナ"` | 158785 2506 41869 2223 28240 24149 28240 45739 |
| 25 | `"안녕하세요 세계"` | `"안녕하세요" " 세계"` | 238129 66976 |
| 26 | `"مرحبا بالعالم"` | `"مرحبا" " بالعالم"` | 5761 1799 19734 83585 9059 |
| 27 | `"नमस्ते दुनिया"` | `"नमस्ते" " दुनिया"` | 244401 234679 147874 |
| 28 | `"emoji 👍🏽 family 👨‍👩‍👧 flags 🇩🇪"` | `"emoji" " 👍🏽" " family" " 👨‍👩‍👧" " flags" " 🇩🇪"` | 109340 71301 1141 138216 1189 10049 71301 1168 2898 84930 1169 2898 84930 1167 41247 228449 1169 137245 1170 |
| 29 | `"é combining à́ !́x"` | `"é" " combining" " à́" " !́" "x"` | 1101 6872 68765 1263 34299 6872 2679 6872 1120 |
| 30 | `"{\"city\": \"Paris\", \"days\": [1, 2]}"` | `"{\"" "city" "\":" " \"" "Paris" "\"," " \"" "days" "\":" " [" "1" "," " " "2" "]}"` | 3745 27348 1557 1418 65852 1588 1418 48897 1557 1638 1049 1044 1032 1050 21466 |
| 31 | `"Ünïcödé nbsp　ideographic"` | `"Ünïcödé" " nbsp" "　ideographic"` | 154964 143135 1792 53480 11551 13313 43373 1841 27942 |
| 32 | `"\t\tindented\n"` | `"\t" "\tindented" "\n"` | 1009 1009 1660 59215 1010 |

A few more single values: `" "` 1032, `"\n"` 1010, `"\n\n"` 1266, `"  "` 1256, `"    "` 1257, `"\t"` 1009, `"A"`
1065, `"a"` 1097, `"é"` 1346, `"€"` 2926, `"😀"` 86012 1128, `" the"` 1327, `"The"` 2599, `"1000000"` 1049 1860 1860,
`"١٢٣٤"` 6706 69108 11240, `"[THINK]"` (as text) 1091 10339 46300 1093, `"<s>"` (as text) 169258 1062.

## 9. Open points

- No second oracle for the final ids on this machine. Before shipping, compare a few thousand texts with
  mistral-common or llama.cpp's `tekken-num3` tokenizer (llama.cpp's GGUF conversion keeps the same ranks), e.g. on
  the machine that converts the model, or with llama.cpp's `llama-tokenize` once a GGUF exists.
- Unicode version of the training-time regex (section 4).
- `token_str` is ignored; if a future tekken.json has `null` token_str (allowed by the format) nothing changes.
