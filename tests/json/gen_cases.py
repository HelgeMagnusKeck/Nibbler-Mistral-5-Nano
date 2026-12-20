# gen_cases.py - writes cases.bin, the differential test data of json_tests: several thousand JSON texts, random
# and adversarial, each with what Python's json module makes of it: rejected, or the bytes json.dumps prints for
# both ensure_ascii settings and for other separators and indents. Python is the oracle; where the engine
# decides differently on purpose (README.md of src/json), the oracle below applies the same rule.
#
# usage:  python -I gen_cases.py            (writes cases.bin next to this file; same output on every run)
import decimal
import json
import json.decoder
import json.scanner
import math
import os
import random
import re
import struct
import sys

SEED = 20261207
MAX_DEPTH = 256                      # ParseOptions::max_depth
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cases.bin")

# The C scanner is the reference: it accepts ASCII digits only, as RFC 8259 says.
assert json.decoder.c_scanstring is not None and json.decoder.scanstring is json.decoder.c_scanstring
assert json.scanner.c_make_scanner is not None and json.scanner.make_scanner is json.scanner.c_make_scanner

SURROGATE = re.compile("[\ud800-\udfff]")
DBL_MAX_INT = int(sys.float_info.max)          # 2**1024 - 2**971
ROUNDS_TO_INF = 2**1024 - 2**970               # the first integer that rounds to infinity


class Reject(Exception):
    """The engine rejects this text by its own rule, although Python reads it."""


# ---- the oracle ---------------------------------------------------------------------------------------------

def parse_float(text):
    value = float(text)
    if math.isinf(value):
        raise Reject("a number beyond the range of a double")
    return value


def parse_int(text):
    value = int(text)                # more than 4300 digits: ValueError
    if abs(value) >= ROUNDS_TO_INF:
        raise Reject("an integer beyond the range of a double")
    return value


def parse_constant(text):
    raise Reject("NaN and Infinity are not JSON")


def pairs_hook(pairs):
    # Escaped lone surrogates become U+FFFD first; then the keys behave as in a Python dict.
    members = {}
    for key, value in pairs:
        members[SURROGATE.sub("\ufffd", key)] = value
    return members


def replace_surrogates(value):
    if isinstance(value, str):
        return SURROGATE.sub("\ufffd", value)
    if isinstance(value, list):
        return [replace_surrogates(item) for item in value]
    if isinstance(value, dict):
        return {key: replace_surrogates(item) for key, item in value.items()}
    return value


def nesting(text):
    """Deepest nesting of arrays and objects in a text that json.loads accepted."""
    depth = deepest = 0
    in_string = False
    i = 0
    while i < len(text):
        c = text[i]
        if in_string:
            if c == "\\":
                i += 1
            elif c == '"':
                in_string = False
        elif c == '"':
            in_string = True
        elif c in "[{":
            depth += 1
            deepest = max(deepest, depth)
        elif c in "]}":
            depth -= 1
        i += 1
    return deepest


def oracle(data):
    """The value the engine must read from these bytes, or Reject/ValueError."""
    text = data.decode("utf-8")      # strict: invalid UTF-8 is a UnicodeDecodeError, a ValueError
    if text.startswith("\ufeff"):
        text = text[1:]              # one byte order mark is ignored, as json.loads does for bytes
    try:
        value = json.loads(text, parse_float=parse_float, parse_int=parse_int, parse_constant=parse_constant,
                           object_pairs_hook=pairs_hook)
    except RecursionError:
        raise Reject("nested too deeply even for Python")
    if nesting(text) > MAX_DEPTH:
        raise Reject("nested too deeply")
    return replace_surrogates(value)


# How dump() is asked to print: (ensure_ascii, item separator, key separator, indent); None = unset.
DEFAULT_ASCII = (True, None, None, None)
DEFAULT_UTF8 = (False, None, None, None)
VARIANTS = [
    (False, None, None, "  "),       # indent=2
    (True, None, None, "    "),      # indent=4
    (True, ",", ":", None),          # the compact form
    (False, ", ", ": ", ""),         # indent=0 with the one-line separators: spaces before the line breaks
    (False, " ,", " = ", "\t"),
    (True, None, ":", None),
    (False, ";", None, None),
    (True, "", "", None),
]


def dumps(value, options):
    ensure_ascii, item, key, indent = options
    if item is None:
        item = ", " if indent is None else ","      # json.dumps does the same when separators is None
    if key is None:
        key = ": "
    return json.dumps(value, ensure_ascii=ensure_ascii, allow_nan=False, separators=(item, key),
                      indent=indent).encode("utf-8")


# ---- texts --------------------------------------------------------------------------------------------------

CASES = []     # (group, bytes)


def add(group, text):
    if isinstance(text, str):
        text = text.encode("utf-8", "surrogatepass")
    CASES.append((group, text))


def wrapped(group, text):
    """A scalar at the root and in the places where something follows it."""
    add(group, text)
    add(group, "[" + text + "]")
    add(group, '{"k":' + text + "}")
    add(group, " " + text + "\n")
    add(group, "[" + text + "," + text + " ]")


INTEGERS = [
    "0", "-0", "1", "-1", "9", "10", "-10", "99", "100", "2147483647", "2147483648", "-2147483648", "-2147483649",
    "4294967295", "4294967296", "9007199254740991", "9007199254740992", "9007199254740993", "999999999999999999",
    "1000000000000000000", "9223372036854775806", "9223372036854775807", "9223372036854775808",
    "9223372036854775809", "-9223372036854775807", "-9223372036854775808", "-9223372036854775809",
    "9999999999999999999", "-9999999999999999999", "10000000000000000000", "18446744073709551615",
    "18446744073709551616", "-18446744073709551616", "123456789012345678901234567890",
    "-123456789012345678901234567890", "1" + "0" * 307, "1" + "0" * 308, "9" * 308, "9" * 309, "1" + "0" * 309,
    "-" + "9" * 309, str(DBL_MAX_INT), str(DBL_MAX_INT + 1), str(-DBL_MAX_INT), str(ROUNDS_TO_INF - 1),
    str(ROUNDS_TO_INF), str(-ROUNDS_TO_INF), str(1 - ROUNDS_TO_INF), str(2**1024), "1" + "0" * 4299,
    "1" + "0" * 4300, "-1" + "0" * 5000,
]

FLOATS = [
    "0.0", "-0.0", "0.1", "0.5", "1.0", "1.5", "-1.5", "0e0", "0E0", "-0e0", "0e-0", "0e+0", "0.0e0", "1e0", "1E0",
    "1e+0", "1e-0", "1e1", "1e2", "1E2", "1e+2", "1e-2", "1.0e2", "1.000", "1.500", "10.0", "100.0", "1e15", "1e16",
    "1e17", "1e21", "1e22", "1e23", "1e-4", "1e-5", "0.0001", "0.00001", "0.000123", "123456789012345.6",
    "1234567890123456.7", "12345678901234567.8", "9999999999999998.0", "9999999999999999.0", "0.30000000000000004",
    "0.1e1", "5e-324", "4.9e-324", "4.9406564584124654e-324", "2.4703282292062327e-324", "2.4703282292062328e-324",
    "2.5e-324", "1e-323", "2.2250738585072014e-308", "2.2250738585072011e-308", "2.2250738585072009e-308",
    "2.225073858507201e-308", "1.7976931348623157e308", "1.7976931348623158e308", "1.7976931348623159e308",
    "1.8e308", "1e308", "1e309", "-1e309", "1e400", "1e-400", "-1e-400", "1e999999999999", "1e-999999999999",
    "0e999999999999", "0.0e-999999999999", "1e99999999999999999999999", "-1e-99999999999999999999999",
    "0e99999999999999999999999", "1" + "0" * 400 + "e-400", "0." + "0" * 400 + "1e400", "0." + "0" * 400 + "1e401",
    "1" + "0" * 400 + "e-390", "0." + "0" * 330 + "1", "1" + "0" * 310 + ".0", "1" + "0" * 308 + ".0",
    "123456789012345678901234567890.0", "0.123456789012345678901234567890",
    "1.00000000000000011102230246251565404236316680908203125",
    "1.00000000000000011102230246251565404236316680908203126",
    "1.00000000000000011102230246251565404236316680908203124",
    "1.00000000000000033306690738754696212708950042724609375",
    "9007199254740993.0", "9007199254740993.00000000000000000001", "9007199254740992.99999999999999999999",
    "9007199254740992e22", "9007199254740993e22", "9007199254740992e-22", "9007199254740993e-22", "1e-22", "1e-23",
    "123e-22", "0.1e-22", "4503599627370496.5", "4503599627370497.5", "4503599627370498.5", "0.000001", "1e-7",
    "123456.789e3", "1.7976931348623157E+308", "4.35", "0.285", "1.005", "2.675", "1e05", "1e+05", "1E-005", "1e000",
    "1.0000000000000000000000000", "0.0000000000000000000000001", "-0.00", "3.141592653589793",
    "2.718281828459045", "-65.613616999999977", "0.7", "0.95", "1e-10", "6.02214076e23", "6.62607015e-34",
    "17976931348623157" + "0" * 292 + ".0", "0.000000000000000000000000000000000000000000001e45", "1E400",
    "100e-2", "1.5e300", "1.5e-300", "12345678901234567890e-20", "0.99999999999999999", "0.9999999999999999",
    "72057594037927945.0", "72057594037927941.0", "5e-325", "3e-324", "7.4e-324", "7.5e-324",
]

BAD_NUMBERS = [
    "+1", ".5", "5.", "1.e5", "1e", "1e+", "1e-", "--1", "-", "- 1", "01", "-01", "00", "0x10", "1_000", "1,000",
    "1.2.3", "1e2e3", "1e2.5", "Infinity", "-Infinity", "NaN", "nan", "inf", "-inf", "1f", "1.0f", "1L", "0b1", "0o7",
    "\uff11", "1.\u0662", "-.5", "1.-5", "1 e5", "1e 5", "e5", "E5", "0e", "0.", "-0.", "0.e1", "1.0e", "1.0e+", "2.",
    "-2.", "0.3e", "0.3e+", "0E", "1eE2", "+0", "-+1", "+-1", "1+1", "1-1", "0-0", "0.0.0", "1/2", "0123", "-00",
    "1e1.0", "0x", "1a", "-a", "-\"1\"", "1.0.", "1..0", "1e++1", "1e+-1", "-e1", "0e1e1", "\u0661",
]

WORDS = [
    "true", "false", "null", "True", "False", "None", "TRUE", "nul", "tru", "fals", "nulll", "truee", "true false",
    "nullx", "n", "t", "f", "undefined", "NULL", "[tru]", "[nul]", "[fals]", "true,", "[true,false,null]",
    "[true,false,nul]", "[truefalse]", "nulltrue", "[null,]", "tRue", "fAlse", "nUll", "[t]", "[f]", "[n]",
]

BAD_STRUCTURE = [
    "", " ", "\n", "\t\r\n ", "[", "]", "{", "}", "[]]", "[[]", "{}}", "{{}", "[}", "{]", "[,]", "[1,]", "[,1]",
    "[1,,2]", "[1 2]", "[1:2]", "{,}", '{"a"}', '{"a":}', '{"a":1,}', '{,"a":1}', '{"a":1,,"b":2}',
    '{"a":1 "b":2}', '{"a" 1}', '{"a"::1}', '{"a":1:2}', "{a:1}", "{'a':1}", "{1:2}", "{null:1}", "{true:1}",
    '{"a":1}{}', "[][]", "[] []", "1 2", '"a" "b"', '{"a":1}}', "[1]]", "[1],", ",", ":", '":"', "[:]", "{:}",
    '{"a":1;"b":2}', "[1;2]", "(1)", "<1>", "[1,2", '{"a":1', '{"a":', '{"a"', '{"', '["', '["a', '["a"', '["a",',
    "// comment\n1", "/* c */ 1", "1 // c", "[1, /* c */ 2]", "#", "[1,2]#", "\x00", "[\x00]", "1\x00", "[1]\x00",
    "\x0c1", "\x0b1", "\u00a01", "1\u00a0", "\u20281", "\ufeff\ufeff1", "1\ufeff", "[\ufeff]", "\ufeff", "\ufeff ",
    "[1,2,3", "[1,2,3,", '{"a":[1,2,{"b":', '{"a":[}', '[{"a":1]', '[[[[', ']]]]', '{"a":{"b":{"c":',
    '[1}', '{"a":1]', "[1,\n]", '{\n"a":1,\n}', "[\"a\":1]", '{"a","b"}', '{"a":1,"b"}', '{[1]:2}', '{{}:1}',
    "[1,2]]", "[1,2],[3]", "{}{}", "{},{}", "[],", "[] ,", "nul l", "[1,2,3]x", "x[1,2,3]", "=1", "a", "abc", "@",
    "`1`", "[`]", "\\n", "[\\n]", "\\u0031", "[1\\n]", "1\x1a", "\x1f1", "[1,\x7f2]", "\x7f",
]

GOOD_STRUCTURE = [
    "[]", "{}", "[[]]", "[{}]", '{"a":{}}', '{"a":[]}', "[[],[]]", "[{},{}]", "[[[[[[[[[[]]]]]]]]]]", '{"":""}',
    '{"":{"":{"":{}}}}', "[1]", "[1,2]", '{"a":1}', '{"a":1,"b":2}', " [ 1 , 2 ] ", ' { "a" : 1 , "b" : 2 } ',
    "\t[\r\n1\t,\r\n2\n]\r\n", "\ufeff[]", "\ufeff 1", "\ufeff\n{}\n", '"a"', "1", "true", "null", '""', '[""]',
    '[null,true,false,0,"",[],{}]', '{"a":null,"b":true,"c":false,"d":0,"e":"","f":[],"g":{}}',
    '[1,[2,[3,[4,[5,[6]]]]]]', '{"a":{"b":{"c":{"d":{"e":{"f":1}}}}}}', "[[1,2],[3,4],[5,6]]",
    '[{"a":1},{"a":2},{"a":3}]', '{"a":[1,2,3],"b":[4,5,6]}', "[ ]", "{ }", "[\n]", "{\n}", "[[ ]]", "[{ }]",
]

GOOD_STRINGS = [
    '"\x7f"', '"\\u007f"', '"\\u0000"', '"\\/"', '"/"', '"\\b\\f\\n\\r\\t\\"\\\\"', '"\\u0022"', '"\\u005c"',
    '"\\u005C"', '"\\uD83D\\uDE00"', '"\\ud83d\\ude00"', '"\\uDBFF\\uDFFF"', '"\\uD800\\uDC00"', '"\\uFFFF"',
    '"\\uFFFE"', '"\\u2028\\u2029"', '"\u2028\u2029"', '"\\u00e9"', '"\\u00E9"', '"\u00e9"', '"\\u4e2d\\u6587"',
    '"\u4e2d\u6587"', '"\U0001f600"', '"\\u0041\\u0042"', '"a\\u0000b"', '"\\u0000\\u0000"', '"\\\\\\\\"',
    '"\\"\\"\\""', '"\\n\\n\\n\\n"', '"\\r\\n"', '"\\t\\t\\tx"', '"a/b\\/c"', '"\\u0020"', '"\\u007F\\u0080"',
    '"\\u07FF\\u0800"', '"\\uD7FF\\uE000"', '"\\uFFFD"', '"\ufffd"', '"\\u00000"', '"\\u00411"', '"\\\\u0041"',
    '"\\\\\\u0041"', '"\\\\n"', '"\\u005cn"', '"\U0010ffff"', '"\U00010000"', '"\ud7ff\ue000\uffff"',
    '"\x7f\x7f\x7f"', '" "', '"  "', '"\\u00e9\u00e9\\u00e9"', '"null"', '"true"', '"1"', '"[]"', '"{}"',
    '"\\"quoted\\""', '"C:\\\\Users\\\\x\\\\file.txt"', '"line1\\nline2\\n"', '"tab\\there"', '"{\\"a\\": 1}"',
    '"{\\"path\\": \\"C:\\\\\\\\tmp\\\\\\\\a.txt\\", \\"text\\": \\"a\\\\nb\\"}"',
]

LONE_SURROGATES = [
    '"\\ud800"', '"\\udbff"', '"\\udc00"', '"\\udfff"', '"\\ud83d"', '"\\ude00"', '"\\ud83dabc"', '"abc\\ud83d"',
    '"\\ud83d\\n"', '"\\ud83d\\u0041"', '"\\ud83d\\ud83d\\ude00"', '"\\ude00\\ud83d"', '"x\\udc00y"',
    '"\\ud83d\\\\ude00"', '"\\ud83d\\ud83d"', '"\\ude00\\ude00"', '"\\ud83d \\ude00"', '"\\ud83d\\u00e9"',
    '"\\ud83d\u00e9"', '"\\ud83d\U0001f600"', '"\\uD83D\\uD83D\\uD83D"', '"\\uDE00\\uD83D\\uDE00\\uDE00"',
    '{"\\ud800":1}', '{"\\ud800":1,"\\udc00":2}', '{"\\ud800":1,"\\ufffd":2}', '{"\\ufffd":1,"\\ud800":2,"a":3}',
    '{"\\ud800":1,"\\ufffd":2,"\\ud800":3}', '["\\ud800","\\udfff"]', '"\\ud800\\udbff\\udc00"',
    '"\\udbff\\udc00\\udc00"', '"0123456789abcdef\\ud83d"', '"0123456789abcde\\ud83d\\ude00\\ude00"',
]

BAD_STRINGS = [
    '"', '"a', '"\\"', '"\\', '"\\x41"', "\"\\'\"", '"\\a"', '"\\0"', '"\\U0041"', '"\\u"', '"\\u1"', '"\\u12"',
    '"\\u123"', '"\\u123', '"\\u12', '"\\u1', '"\\u', '"\\u12G4"', '"\\u 123"', '"\\u+123"', '"\\u-123"',
    '"\\uD83D\\u"', '"\\uD83D\\uZZZZ"', '"\\uD83D\\uDE0"', '"\\ud83d\\ude0', '"\\ud83d\\ude', '"\\ud83d\\u',
    '"\\ud83d\\', '"\x00"', '"\x01"', '"\x1f"', '"\n"', '"\r"', '"\t"', '"a\tb"', '{"a\tb":1}', "'single'",
    '"a"b"', '"abc\\', '"abc\\u00', '"\\u00e"', '"\\u00eg"', '"\\uGGGG"', '"\\u00\\u0041"', '"\\ u0041"',
    '"\\N"', '"\\T"', '"\\v"', '"\\e"', '"\\ "', '"\\\n"', '"\\1"', '"\\ud83d\\ude00\\"', '"\\\\\\"', '"\x08"',
    '"\x0c"', '"abcdefghijklmnop\x01"', '"abcdefghijklmnopqrstuvwxyz\\q"', '"\\u00zz"', '"\\u0x41"', '["\\"]',
    '{"\\":1}', '"\\uD83D\\uDE00\\uD83D\\uDE0', '"\\u{41}"', '"\\u41"',
]

# Byte sequences inside a string: (bytes, comment)
UTF8 = [
    b"\x80", b"\xbf", b"\xc0\x80", b"\xc1\xbf", b"\xc2", b"\xc2\x41", b"\xc2\xc2", b"\xe0\x80\x80", b"\xe0\x9f\xbf",
    b"\xe0\xa0", b"\xe0\xa0\x41", b"\xed\xa0\x80", b"\xed\xbf\xbf", b"\xed\xa0\xbd\xed\xb8\x80", b"\xef\xbf",
    b"\xf0\x80\x80\x80", b"\xf0\x8f\xbf\xbf", b"\xf0\x90\x80", b"\xf0\x90\x80\x41", b"\xf4\x90\x80\x80",
    b"\xf5\x80\x80\x80", b"\xf7\xbf\xbf\xbf", b"\xf8\x88\x80\x80\x80", b"\xfc\x84\x80\x80\x80\x80", b"\xfe", b"\xff",
    b"\xc2\x80", b"\xdf\xbf", b"\xe0\xa0\x80", b"\xe1\x80\x80", b"\xec\xbf\xbf", b"\xed\x9f\xbf", b"\xee\x80\x80",
    b"\xef\xbf\xbf", b"\xf0\x90\x80\x80", b"\xf1\x80\x80\x80", b"\xf3\xbf\xbf\xbf", b"\xf4\x8f\xbf\xbf",
    b"\xe4\xb8", b"\xf0\x9f\x98", b"\xf0\x9f", b"\xf0", b"\xe4", b"\xc3\xa9\xc3", b"\xe4\xb8\xad\xe6",
    b"\xc3\x28", b"\xa0\xa1", b"\xe2\x28\xa1", b"\xe2\x82\x28", b"\xf0\x28\x8c\xbc", b"\xf0\x90\x28\xbc",
    b"\xf0\x28\x8c\x28", b"\xef\xbb\xbf", b"\xc3\xa9", b"\xe4\xb8\xad", b"\xf0\x9f\x98\x80",
]


def add_fixed():
    for text in INTEGERS + FLOATS:
        wrapped("numbers", text)
        if not text.startswith("-"):
            add("numbers", "-" + text)
    for text in BAD_NUMBERS:
        wrapped("numbers", text)
    for text in WORDS:
        add("literals", text)
    for text in BAD_STRUCTURE + GOOD_STRUCTURE:
        add("structure", text)
    for text in GOOD_STRINGS + LONE_SURROGATES + BAD_STRINGS:
        add("strings", text)
        add("strings", "[" + text + "]")
        add("strings", "{" + text + ":" + text + "}")
        add("strings", '{"abcdefghijklmnopqrstuvwxyz":' + text + ',"x":1}')
    for sequence in UTF8:
        for before in (b"", b"a", b"0123456789abcde", b"0123456789abcdef", b"\\n", b"0123456789abc\\\\"):
            for after in (b"", b"z", b"0123456789abcdefg"):
                add("utf8", b'"' + before + sequence + after + b'"')
        add("utf8", b'"' + sequence)                      # the text ends inside or right after the sequence
        add("utf8", b'"\\t' + sequence)
        add("utf8", sequence)                             # outside of any string
        add("utf8", b"[" + sequence + b"]")
        add("utf8", b'{"' + sequence + b'":"' + sequence + b'"}')
        add("utf8", b"[1]" + sequence)


# Something that needs attention inside a string, at every position of the 16-byte blocks the reader works in.
SPECIALS = [
    '\\"', "\\\\", "\\n", "\\/", "\\u00e9", "\\u4E2d", "\\ud83d\\ude00", "\\ud83d", "\\udc00", "\\u0000",
    "\u00e9", "\u4e2d", "\U0001f600", "\x7f", "\\n\\n\\n", "\\\\\\\\\\\\", "\u00e9\u4e2d\U0001f600",
    "\x01", "\\x", "\\u12", "\t", "\\", '"',
]


def add_positions(rng):
    for special in SPECIALS:
        for before in range(0, 36):
            after = rng.choice((0, 0, 1, 2, 7, 15, 16, 17, 31, 40))
            body = "a" * before + special + "b" * after
            add("positions", '"' + body + '"')
            if before % 3 == 0:
                add("positions", '{"' + body + '":["' + body + '"]}')
            if before % 5 == 0:
                add("positions", '"\\t' + body + '"')     # the same once the string is being copied
    for sequence in (b"\xff", b"\xc3", b"\xe4\xb8", b"\xed\xa0\x80"):
        for before in range(0, 34):
            add("positions", b'"' + b"a" * before + sequence + b'bbbbbbbbbbbbbbbbbbbb"')
            add("positions", b'"\\n' + b"a" * before + sequence)


# ---- random documents -----------------------------------------------------------------------------------------

ALPHABETS = [
    "abcdefghijklmnopqrstuvwxyz", "ABCXYZ0123456789 _-.", " !#$%&'()*+,-./:;<=>?@[]^_`{|}~", '"\\/',
    "".join(chr(c) for c in range(0x20)), "\x7f", "\u00e4\u00f6\u00fc\u00df\u00e9\u00f1\u00a0\u0080\u00ff",
    "\u03b1\u03b2\u03b3\u0416\u0434\u07ff\u0800", "\u4e2d\u6587\u65e5\u672c\u8a9e\ud55c\uae00\u3042",
    "\U0001f600\U0001f680\U00010000\U0010ffff\U0001f1e9\U0001f1ea", "\u2028\u2029\ufffd\ufffe\uffff\ud7ff\ue000\ufeff",
    "\ud800\udbff\udc00\udfff\ud83d\ude00",          # lone surrogates: only as escapes in the text
]


def random_string(rng):
    kind = rng.random()
    if kind < 0.25:
        length = rng.choice((0, 1, 2, 3, 5, 8))
    elif kind < 0.96:
        length = rng.randint(0, 40)
    else:
        length = rng.randint(40, 300)
    alphabets = rng.sample(ALPHABETS, rng.randint(1, 3))
    if rng.random() < 0.6:
        alphabets.append(ALPHABETS[0])
        alphabets.append(ALPHABETS[0])
    return "".join(rng.choice(rng.choice(alphabets)) for _ in range(length))


def random_double(rng):
    kind = rng.random()
    if kind < 0.3:
        while True:
            value = struct.unpack("<d", struct.pack("<Q", rng.getrandbits(64)))[0]
            if math.isfinite(value):
                return value
    if kind < 0.5:
        return rng.choice((1, -1)) * rng.random() * 10.0 ** rng.randint(-30, 30)
    if kind < 0.7:
        return round(rng.uniform(-1000, 1000), rng.randint(0, 6))
    if kind < 0.8:
        return float(rng.randint(-10**17, 10**17))
    if kind < 0.9:
        return rng.choice((1, -1)) * 10.0 ** rng.randint(-323, 308)
    return math.ldexp(rng.choice((1, -1)) * (1 + rng.getrandbits(4) / 16), rng.randint(-1074, 1023))


def random_scalar(rng):
    kind = rng.random()
    if kind < 0.30:
        return random_string(rng)
    if kind < 0.50:
        return rng.choice((0, 1, -1, rng.randint(-1000, 1000), rng.randint(-2**63, 2**63 - 1),
                           rng.randint(-2**70, 2**70), rng.getrandbits(rng.randint(1, 200))))
    if kind < 0.75:
        return random_double(rng)
    return rng.choice((None, True, False))


def random_value(rng, depth, budget):
    """budget: a list of one number, the values the document may still spend."""
    budget[0] -= 1
    kind = rng.random()
    if depth <= 0 or budget[0] <= 0 or kind < 0.4:
        return random_scalar(rng)
    count = rng.choice((0, 1, 1, 2, 2, 3, 4, 5, 8, 12)) if rng.random() < 0.98 else rng.randint(30, 80)
    if kind < 0.7:
        return [random_value(rng, depth - 1, budget) for _ in range(count) if budget[0] > 0]
    members = {}
    for _ in range(count):
        if budget[0] <= 0:
            break
        members[random_string(rng) if rng.random() < 0.6 else rng.choice("abcdefgh") * rng.randint(1, 3)] =             random_value(rng, depth - 1, budget)
    return members


def random_document(rng):
    return random_value(rng, rng.randint(1, 7), [rng.choice((2, 4, 4, 8, 8, 16, 16, 32, 80))])


def spaces(rng, style):
    if style == 0:
        return ""
    if style == 1:
        return rng.choice(("", "", " "))
    return "".join(rng.choice(" \t\r\n") for _ in range(rng.choice((0, 0, 1, 1, 2, 5, 17))))


def write_string(rng, text, escapes):
    """A JSON string for `text` in one of the many spellings that mean the same."""
    out = ['"']
    for ch in text:
        code = ord(ch)
        roll = rng.random()
        if 0xD800 <= code <= 0xDFFF:
            out.append(("\\u%04x" if roll < 0.5 else "\\u%04X") % code)
        elif ch in '"\\' or code < 0x20:
            short = {'"': '\\"', "\\": "\\\\", "\b": "\\b", "\f": "\\f", "\n": "\\n", "\r": "\\r", "\t": "\\t"}
            if ch in short and roll < 0.8:
                out.append(short[ch])
            else:
                out.append(("\\u%04x" if roll < 0.9 else "\\u%04X") % code)
        elif roll >= escapes:
            out.append(ch)
        elif code > 0xFFFF:
            high, low = 0xD800 + ((code - 0x10000) >> 10), 0xDC00 + ((code - 0x10000) & 0x3FF)
            out.append(("\\u%04x\\u%04x" if roll < escapes / 2 else "\\u%04X\\u%04X") % (high, low))
        elif ch == "/" and roll < escapes / 2:
            out.append("\\/")
        else:
            out.append(("\\u%04x" if roll < escapes / 2 else "\\u%04X") % code)
    out.append('"')
    return "".join(out)


def write_number(rng, value):
    if isinstance(value, int):
        return str(value)
    roll = rng.random()
    if roll < 0.5:
        text = repr(value)
    elif roll < 0.65:
        text = "%.17e" % value
    elif roll < 0.75:
        text = "%.25e" % value
    elif roll < 0.85:
        text = "%.20g" % value
    elif roll < 0.92:
        text = format(decimal.Decimal(value), "f")
        if "." not in text:
            text += ".0"
    else:
        text = "%.3e" % value
    if rng.random() < 0.2:
        text = text.replace("e", "E")
    if rng.random() < 0.2:
        text = text.replace("e+", "e").replace("E+", "E")
    if "." not in text and "e" not in text and "E" not in text:
        text += ".0"
    return text


def write_value(rng, value, style, escapes):
    """Our own writer: every legal way to spell a document, so that the reader meets more than one."""
    gap = lambda: spaces(rng, style)
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, str):
        return write_string(rng, value, escapes)
    if isinstance(value, (int, float)):
        return write_number(rng, value)
    if isinstance(value, list):
        return "[" + gap() + ("," + gap()).join(write_value(rng, item, style, escapes) + gap() for item in value) + "]"
    parts = []
    for key, item in value.items():
        parts.append(write_string(rng, key, escapes) + gap() + ":" + gap() + write_value(rng, item, style, escapes)
                     + gap())
        if rng.random() < 0.04:      # the same key once more
            parts.append(write_string(rng, key, escapes) + ":" + write_value(rng, random_scalar(rng), style, escapes))
    return "{" + gap() + ("," + gap()).join(parts) + "}"


def add_random(rng):
    for _ in range(1100):
        value = random_document(rng)
        style = rng.choice((0, 0, 1, 2))
        text = spaces(rng, style) + write_value(rng, value, style, rng.choice((0.0, 0.0, 0.1, 0.5, 1.0))) + \
            spaces(rng, style)
        if rng.random() < 0.03:
            text = "\ufeff" + text
        add("random", text)
    # Python's own two spellings, with and without indent
    for _ in range(200):
        value = replace_surrogates(random_document(rng))
        add("random", json.dumps(value, ensure_ascii=rng.random() < 0.5, indent=rng.choice((None, None, 1, 2, 4))))
    # scalars alone: the text ends right behind them
    for _ in range(500):
        add("random", write_value(rng, random_scalar(rng), 0, rng.choice((0.0, 0.3, 1.0))))
    for _ in range(600):
        add("numbers", write_number(rng, random_double(rng)))


def add_halfway(rng):
    """Decimal texts exactly between two neighbouring doubles and a hair to either side: the hardest to round."""
    context = decimal.Context(prec=800)
    for _ in range(70):
        low = abs(random_double(rng))
        if rng.random() < 0.25:
            low = math.ldexp(1 + rng.getrandbits(52) / 2**52, rng.choice((-1074, -1073, -1060, -1023, -1022, 1023)))
        high = math.nextafter(low, math.inf)
        if not math.isfinite(high):
            continue
        middle = context.divide(context.add(decimal.Decimal(low), decimal.Decimal(high)), decimal.Decimal(2))
        for value in (middle, context.next_minus(middle), context.next_plus(middle)):
            text = str(value)
            add("halfway", text)
            add("halfway", "[-" + text + "]")


def add_objects(rng):
    """Repeated keys: few (compared pair by pair), many (sorted), equal only after unescaping."""
    for _ in range(140):
        count = rng.choice((2, 2, 3, 3, 4, 4, 8, 8, 16, 31, 32, 33, 34, 40, 64, 65, 100, 300))
        pool = [random_string(rng) for _ in range(max(1, int(count * rng.choice((0.3, 0.7, 1.0, 3.0)))))]
        if rng.random() < 0.3:
            pool = ["k%0*d" % (rng.choice((1, 3, 9)), i) for i in range(len(pool))]     # keys of one length
        members = []
        for _ in range(count):
            members.append(write_string(rng, rng.choice(pool), rng.choice((0.0, 0.0, 0.5))) + ":" +
                           str(rng.randint(0, 999)))
        add("objects", "{" + ",".join(members) + "}")
    add("objects", '{"a":1,"b":2,"a":3}')
    add("objects", '{"a":1,"a":2,"a":3,"a":4}')
    add("objects", '{"a":{"a":1,"a":2},"a":{"a":3,"a":[{"b":1,"b":2}]}}')
    add("objects", '{"":1,"":2}')
    add("objects", '{"a":1,"\\u0061":2}')
    add("objects", '{"\\u00e9":1,"\u00e9":2,"e":3}')
    add("objects", '{"a":1,"A":2,"a ":3," a":4,"aa":5}')
    add("objects", '{"ab":1,"a":2,"abc":3,"ab":4,"abcd":5,"a":6}')
    add("objects", '{"12345678":1,"12345679":2,"12345678":3,"123456789":4,"123456780":5,"123456789":6}')


def add_depth():
    for depth in (1, 2, 100, MAX_DEPTH - 1, MAX_DEPTH, MAX_DEPTH + 1, MAX_DEPTH + 2, 2 * MAX_DEPTH, 1000):
        add("depth", "[" * depth + "]" * depth)
        add("depth", "[" * depth + "1" + "]" * depth)
        add("depth", "[" * depth)
        add("depth", '{"a":' * depth + "null" + "}" * depth)
        add("depth", '[{"a":' * (depth // 2) + "[]" + "}]" * (depth // 2))
        add("depth", "[" * depth + "]" * (depth - 1))
        add("depth", "[" * depth + "]" * (depth + 1))
    # far beyond what Python itself can nest
    add("depth", "[" * 30000)
    add("depth", "[" * 5000 + "]" * 5000)
    add("depth", '{"a":' * 5000)
    # too deep only inside a value that a repeated key throws away: still too deep
    add("depth", '{"a":' + "[" * (MAX_DEPTH + 5) + "]" * (MAX_DEPTH + 5) + ',"a":1}')
    add("depth", '{"a":' + "[" * (MAX_DEPTH - 1) + "]" * (MAX_DEPTH - 1) + ',"a":1}')
    add("depth", '"' + "[" * 1000 + '"')
    add("depth", "[" + '"[[[[",' * 300 + "1]")


NASTY = [b'"', b"\\", b"{", b"}", b"[", b"]", b",", b":", b"-", b"+", b".", b"e", b"E", b"0", b"1", b" ", b"\n",
         b"\x00", b"\x7f", b"\xff", b"\xc0", b"\xed\xa0\x80", b"\xc3\xa9", b"\xf0\x9f\x98\x80", b"\\u", b"\\ud83d",
         b"\\n", b'\\"', b"null", b"true", b"1e5", b'""', b"[]", b"{}", b"\t", b"/", b"u", b"a"]


def add_mutations(rng, sources):
    for _ in range(2200):
        data = bytearray(rng.choice(sources))
        for _ in range(rng.choice((1, 1, 1, 2, 3))):
            if not data:
                break
            at = rng.randrange(len(data) + 1)
            kind = rng.random()
            if kind < 0.2:
                del data[at:at + rng.choice((1, 1, 2, 5))]
            elif kind < 0.5:
                data[at:at] = rng.choice(NASTY)
            elif kind < 0.7 and at < len(data):
                data[at:at + 1] = rng.choice(NASTY)
            elif kind < 0.8 and at < len(data):
                data[at] ^= 1 << rng.randrange(8)
            elif kind < 0.9:
                del data[at:]
            else:
                end = min(len(data), at + rng.randint(1, 20))
                data[at:at] = data[at:end]
        add("mutations", bytes(data))
    # every prefix of a few documents: the text may end anywhere
    for text in ('{"a":[1,2.5e3,"x\\ny\\u00e9",true,false,null,{"b":"\u4e2d\U0001f600"}],"c":-0.0}',
                 '[{"role":"user","content":"hi \\"there\\"\\n"},{"k":[[],{}]}]  ',
                 '\ufeff  {"key\\ud83d\\ude00":"\\\\","n":-12.5E-3,"t":true,"f":false,"z":null}'):
        data = text.encode("utf-8")
        for cut in range(len(data) + 1):
            add("prefixes", data[:cut])


# ---- the file ---------------------------------------------------------------------------------------------------

def encode_text(text):
    if text is None:
        return struct.pack("<i", -1)
    data = text.encode("utf-8")
    return struct.pack("<i", len(data)) + data


def main():
    rng = random.Random(SEED)
    add_fixed()
    add_positions(rng)
    add_random(rng)
    add_halfway(rng)
    add_objects(rng)
    add_depth()
    sources = [data for group, data in CASES if group in ("random", "strings", "objects") and len(data) < 400]
    add_mutations(rng, sources)

    groups = []
    records = []
    seen = set()
    stats = {}
    for group, data in CASES:
        if data in seen:
            continue
        seen.add(data)
        if group not in groups:
            groups.append(group)
        try:
            value = oracle(data)
            valid = True
        except (ValueError, Reject):
            valid = False
        outputs = []
        if valid:
            options = [DEFAULT_ASCII, DEFAULT_UTF8]
            flat = nesting(data.decode("utf-8")) <= 40      # indenting 256 levels would fill the file with spaces
            for extra in rng.sample(VARIANTS, 2 if len(data) < 300 else 1):
                if flat or extra[3] is None:
                    options.append(extra)
            for option in options:
                outputs.append(struct.pack("<B", option[0]) + encode_text(option[1]) + encode_text(option[2]) +
                               encode_text(option[3]) + struct.pack("<I", len(dumps(value, option))) +
                               dumps(value, option))
        records.append(struct.pack("<IBBH", len(data), valid, len(outputs), groups.index(group)) + data +
                       b"".join(outputs))
        counts = stats.setdefault(group, [0, 0])
        counts[0 if valid else 1] += 1

    with open(OUT, "wb") as file:
        file.write(b"FP4JCASE" + struct.pack("<III", 1, len(records), len(groups)))
        for group in groups:
            name = group.encode("ascii")
            file.write(struct.pack("<B", len(name)) + name)
        for record in records:
            file.write(record)

    for group in groups:
        print("%-10s %5d accepted %5d rejected" % (group, stats[group][0], stats[group][1]))
    print("%d cases, %d bytes -> %s" % (len(records), os.path.getsize(OUT), OUT))


if __name__ == "__main__":
    main()
