# src/json - JSON for the server

Library target `fp4_json` (standard library only). It reads request bodies into a tree, prints trees in exactly
the bytes of Python's `json.dumps` (the chat template embeds tool definitions that way), and writes streaming
events into a caller's buffer without allocating. Tests: `tests/json` (target `json_tests`).

## Interface

`src/json/json.h` - reading and printing:

| What | Meaning |
|---|---|
| `Document::parse(text, ParseOptions)` | Reads one JSON text (UTF-8, at most 4 GiB - 256 bytes). `false` on failure; `error()` gives an `Errc` and a byte offset. The tree points into the document's arena and into `text`: both must outlive it, `text` unchanged. Parsing again reuses the arena. |
| `ParseOptions` | `max_depth` (default 256, never above `kMaxDepth` = 1024), `max_nodes` (array elements, keys and member values together; default 2^20). Memory of a parse: the text's size plus about 34 bytes per allowed node, allocated once before the first byte is read. |
| `Value` | 16 bytes, trivially copyable. `type()`, `is_*()`, `as_bool()`, `as_int64()`, `as_double()`, `integer_text()`, `as_string()`, `items()`, `members()`, `size()`, `find(key)`, `v["key"]`, `v[i]`. Asking for the wrong type gives the neutral answer (false, 0, empty, a null value), so lookups chain without checks. `Value::boolean/integer/real/string/array/object` build trees by hand (referencing, not copying). |
| `Member` | `{key, value}`; objects keep the order of the text. |
| `message(Errc)`, `locate(text, offset)` | An English sentence for a code; line and column (code points, from 1) of an offset. For error replies. |
| `dump(value, out, DumpOptions)` | Appends exactly what `json.dumps` prints. `DumpOptions`: `ensure_ascii` (default true, as Python), `item_separator`, `key_separator`, `indent` (unset = Python's defaults: `", "`/`": "`, and `","` when an indent is set; `indent` is the text of one level, `"  "` is `indent=2`, `""` is `indent=0`). Fails with `non_finite_number` (as `allow_nan=False`), `too_deep` (beyond 1024 levels) or `out_of_memory`, leaving `out` as it was. |

`src/json/writer.h` - writing without allocation:

| What | Meaning |
|---|---|
| `Writer(buffer, capacity)` | Compact JSON into a caller's buffer. `begin_object/end_object/begin_array/end_array`, `key`, `string`, `integer`, `unsigned_integer`, `number` (fails on inf/NaN), `boolean`, `null`, `raw` (a value that is JSON text already), `append` (bytes outside the comma bookkeeping, for prepared fragments). Commas are placed for you. Never writes past the buffer: `ok()` turns false exactly when the text needs more than `capacity` bytes, and stays false. `reset()` for the next event. |
| `escape(dst, text)` / `escape_ascii(dst, text)` | The inside of a JSON string, as `json.dumps` with `ensure_ascii` False/True. `dst` needs `escape_bound(n)` = 6n + 16 bytes (block stores run ahead). `escape` copies bytes >= 0x80 as they are (pass valid UTF-8); `escape_ascii` writes `\uXXXX` and surrogate pairs, and `�` for each byte that is not UTF-8. |
| `write_int`, `write_uint`, `write_double` | Numbers into `kNumberRoom` (24) bytes; `write_double` prints Python's `repr`. |

### Usage

```cpp
#include "src/json/json.h"
#include "src/json/writer.h"

fp4::json::Document doc;                                  // keep one per worker: the arena is reused
if (!doc.parse(body)) {
    const auto pos = fp4::json::locate(body, doc.error().offset);
    reply_400(fp4::json::message(doc.error().code), pos.line, pos.column);
    return;
}
const fp4::json::Value& req = doc.root();
for (const fp4::json::Value& m : req["messages"].items()) {
    std::string_view role = m["role"].as_string();        // "" if missing or not a string
    std::string_view text = m["content"].as_string();     // valid UTF-8, unescaped
}
std::string tools;
fp4::json::dump(req["tools"], tools, {.ensure_ascii = false});   // the bytes json.dumps(..., ensure_ascii=False) prints

char event[4096];                                         // one streaming event per token, no allocation
fp4::json::Writer w(event, sizeof event);
w.append("data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":").string(piece).append("}}]}\n\n");
if (w.ok()) send(w.view());
```

## Design in ten lines

1. One pass over the text with an explicit stack of open containers and `goto` between states: no recursion, depth bounded by `max_depth` (at most 1024).
2. One allocation per parse, sized from the text before the first byte is read (`length / 2 + 1` nodes suffice for any text): nodes, the open-value stack, a sort index and the unescaped strings; a reused `Document` does not allocate again.
3. A value's children are moved from the stack into the node area when its container closes, so arrays and objects are contiguous spans in text order.
4. Strings are scanned 16 bytes at a time with NEON for quote, backslash and control bytes; a string without escapes is a view into the text, one with escapes is copied into the arena with the one-letter escapes replaced inside the same loop.
5. UTF-8 is checked once per string that has a byte >= 0x80, 16 or 64 bytes at a time with three nibble-table lookups per byte pair (`utf8.cpp`); the exact place of an error is found afterwards by the scalar definition `utf8_sequence()`.
6. Numbers: an integer without fraction or exponent is an exact int64, or kept as its digits (like Python's unbounded int); other numbers use one exact multiplication/division when mantissa and power of ten are exact doubles, else `std::from_chars` (correctly rounded).
7. Repeated keys end as in a Python dict (first place, last value): up to 32 members compared pair by pair, larger objects through a sort of an index, so any input is O(n log n).
8. The printer walks the tree with an explicit stack and writes through a 16 KB stack buffer into the `std::string`; escaping and numbers are the writer's own functions, so `dump()` and `Writer` agree byte for byte.
9. Escaping stores a whole 16-byte block first and then patches the few bytes that need an escape, found from one comparison mask; after each escape the rest of the block is stored again from a table shuffle.
10. `write_double` takes the shortest round-trip digits from `std::to_chars` (the digits Python's repr uses) and lays them out by Python's rule: exponent form below 1e-4 and from 1e16, two-digit exponents, `.0` for whole numbers.

## Decisions (where Python would do something else)

- **Lone surrogates.** `\uD800` without a following low surrogate escape, and a lone `\uDC00`, become U+FFFD (the replacement character, bytes `EF BF BD`). Python keeps a lone surrogate, which cannot be encoded as UTF-8 and so could not go into the prompt; rejecting the request would refuse texts that clients really send (cut-off emoji in tool output). Two keys that differ only in lone surrogates become equal.
- **Numbers beyond a double.** Python reads `1e400` as infinity and integers of any length up to 4300 digits. Here a number whose value rounds to infinity (from `2^1024 - 2^970` on) is rejected with `number_out_of_range`; `as_double()` is therefore always finite. Underflow (`1e-400`) gives 0.0 or -0.0, as in Python.
- **`NaN`, `Infinity`, `-Infinity`** are not JSON and are rejected (Python accepts them). `dump()` refuses non-finite doubles (Python's `allow_nan=False`).
- **A byte order mark** at the start is skipped (RFC 8259 allows it; Python's `json.loads` does the same for bytes).
- **Invalid UTF-8** anywhere is an error (`invalid_utf8`) with the offset of the first bad byte; so are raw control characters in strings, unknown escapes and `\u` without four hex digits.
- Everything else follows RFC 8259 and Python's `json.loads` exactly: the differential test checks both directions on 9,953 texts.

## Measurements

`json_tests speed`, 2026-12-07, one thread pinned to a performance core, fastest of several runs; while other
agents kept about 19 of the 20 cores busy (numbers on an idle machine were 3-15 % higher).

| What | Result | Required |
|---|---|---|
| read a 21.0 MB chat request (1592 messages, 795 tool calls, a backslash every 15 bytes, 2.7 % non-ASCII), arena reused | 2.34 GB/s (9.0 ms) | 1 GB/s |
| the same with a new `Document` each time (57 MB arena) | 1.66 GB/s | |
| read 20 MB that are one base64 string (a view) | 26 GB/s | |
| read 20 MB of Chinese, German, Russian and French text | 5.0 GB/s | |
| read 5.4 MB of small records | 0.85 GB/s (6.6 ns per value) | |
| read a 310-byte request, arena reused / new document | 201 ns / 224 ns | |
| read a double: up to 8 digits / 17 digits | 8.1 ns / 86 ns | |
| escape 18.4 MB of message text (code and prose), `ensure_ascii` False / True | 2.72 / 2.35 GB/s | 1 GB/s |
| escape 16 MB with nothing to escape | 13.6 GB/s | |
| write one streaming event field by field (195 bytes) / from a prepared head and tail | 111 ns / 19 ns | well under 1 us |
| write an integer / a double as Python's repr | 4.2 ns / 32 ns | |
| print 24 tool definitions as `json.dumps` does (22.5 KB) | 16 us (1.39 GB/s) | |
| print the whole 21 MB request, `ensure_ascii` False / True | 2.40 / 2.09 GB/s | |

Where the time goes: a request is mostly long strings, so reading is the 16-byte scan plus the copy of strings
with escapes (about one escape per 15 bytes in the test request); small records are bound by the per-value
dispatch (about 6.6 ns each). A new `Document` per request costs a fresh 57 MB allocation and its page faults:
keep one per worker.

## Tests (`json_tests [conformance] [differential] [robustness] [attack] [speed]`, about 8 s)

- **conformance**: hand-written valid and invalid texts with the expected reason and byte offset, values and lookups, limits, the arena's reuse and moves, both escapers against a byte-by-byte reference, the printer's options, the writer into buffers of every size, 700,000 numbers.
- **differential**: `gen_cases.py` (run with `python -I`; deterministic) asks Python's `json` module about 9,953 random and adversarial texts and stores, in `cases.bin`, whether it reads each and what `json.dumps` prints for both `ensure_ascii` settings and other separators and indents (21,794 printed forms); the decisions above are applied by the oracle. Every text lies against an inaccessible page.
- **robustness**: 1.2 million random byte strings, random JSON pieces and damaged documents against guard pages; whatever is accepted prints and reads back unchanged; the writer with random calls into buffers of random size.
- **attack** (added by the review): 400,000 strings with escapes, surrogates and broken UTF-8 at every alignment against an independent byte-at-a-time decoder (and that unescaped strings are views); every 2-byte sequence and the corners of 3- and 4-byte sequences at the 16- and 64-byte block edges, and cut sequences before ASCII of every length (345,288 texts); 600,000 numbers against `strtoll`/`strtod` bit for bit; 70,000 repeated keys and 2^19 distinct keys at the node limit.
- **speed**: the table above; a missed requirement fails the test.
