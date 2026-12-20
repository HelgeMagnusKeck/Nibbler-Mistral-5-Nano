// conformance.cpp - cases written by hand for the reader, the printer and the writer: what RFC 8259 allows and
// forbids, with the position and the reason of every rejection, and the behaviour the server relies on.
#include "src/json/json.h"
#include "src/json/writer.h"
#include "tests/json/check.h"

#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

using namespace fp4::json;
using namespace std::string_view_literals;

namespace {

// Every text is parsed from a copy that ends at an inaccessible page: a read past its end is a fault.
const test::Guarded& guarded() {
    static const test::Guarded memory(4 << 20);
    return memory;
}

bool parse(Document& document, std::string_view text, const ParseOptions& options = {}) {
    std::snprintf(test::context, sizeof test::context, "parsing %s", test::printable(text, 100).c_str());
    return document.parse(guarded().place(text), options);
}

std::string printed(const Value& value, const DumpOptions& options = {}) {
    std::string out;
    CHECK(dump(value, out, options) == Errc::ok);
    return out;
}

// ---- the reader ---------------------------------------------------------------------------------------------

void reader_accepts() {
    // text -> what json.dumps prints for it (ensure_ascii=True)
    static constexpr std::pair<std::string_view, std::string_view> cases[] = {
        {"null", "null"},
        {"true", "true"},
        {"false", "false"},
        {"0", "0"},
        {"-0", "0"},
        {"-0.0", "-0.0"},
        {"7", "7"},
        {"-7", "-7"},
        {"1e2", "100.0"},
        {"1E+2", "100.0"},
        {"1e-2", "0.01"},
        {"1.0", "1.0"},
        {"1.50", "1.5"},
        {"1e22", "1e+22"},
        {"1e16", "1e+16"},
        {"1e15", "1000000000000000.0"},
        {"0.0001", "0.0001"},
        {"0.00001", "1e-05"},
        {"1e-400", "0.0"},
        {"-1e-400", "-0.0"},
        {"9223372036854775807", "9223372036854775807"},
        {"-9223372036854775808", "-9223372036854775808"},
        {"9223372036854775808", "9223372036854775808"},
        {"-9223372036854775809", "-9223372036854775809"},
        {"12345678901234567890123456789", "12345678901234567890123456789"},
        {"1.7976931348623157e308", "1.7976931348623157e+308"},
        {"5e-324", "5e-324"},
        {"\"\"", "\"\""},
        {"\"abc\"", "\"abc\""},
        {"[]", "[]"},
        {"{}", "{}"},
        {" [ 1 , 2 ] ", "[1, 2]"},
        {"\t\r\n []\n", "[]"},
        {"{\"a\":1}", "{\"a\": 1}"},
        {" { \"a\" : 1 , \"b\" : [ ] } ", "{\"a\": 1, \"b\": []}"},
        {"\xEF\xBB\xBF[]", "[]"},
        {"\xEF\xBB\xBF 1 ", "1"},
        {R"("\u0041\/\b\f\n\r\t\"\\")", R"("A/\b\f\n\r\t\"\\")"},
        {R"("\u00e9\u00E9")", R"("\u00e9\u00e9")"},
        {R"("\ud83d\ude00")", R"("\ud83d\ude00")"},
        {R"("\uD83D\uDE00")", R"("\ud83d\ude00")"},
        {R"("\ud83d")", R"("\ufffd")"},
        {R"("\ude00")", R"("\ufffd")"},
        {R"("\ude00\ud83d")", R"("\ufffd\ufffd")"},
        {R"("\ud83dx")", R"("\ufffdx")"},
        {R"("\ud83d\u0041")", R"("\ufffdA")"},
        {R"("\ud83d\ud83d\ude00")", R"("\ufffd\ud83d\ude00")"},
        {R"("\ud83d\\ude00")", R"("\ufffd\\ude00")"},
        {R"("\u0000")", R"("\u0000")"},
        {"\"\x7f\"", R"("\u007f")"},
        {"\"\xC3\xA9\"", R"("\u00e9")"},
        {"\"\xE4\xB8\xAD\"", R"("\u4e2d")"},
        {"\"\xF0\x9F\x98\x80\"", R"("\ud83d\ude00")"},
        {"\"\xF4\x8F\xBF\xBF\"", R"("\udbff\udfff")"},
        {"\"\xEF\xBF\xBF\"", R"("\uffff")"},
        {"\"\xED\x9F\xBF\xEE\x80\x80\"", R"("\ud7ff\ue000")"},
        {R"({"a":1,"b":2,"a":3})", R"({"a": 3, "b": 2})"},
        {R"({"a":1,"\u0061":2})", R"({"a": 2})"},
        {R"({"":1,"":2,"":3})", R"({"": 3})"},
        {R"({"\ud800":1,"\ufffd":2,"\ud800":3})", R"({"\ufffd": 3})"},
        {"[[[]]]", "[[[]]]"},
        {R"({"a":{"b":[{"c":null}]}})", R"({"a": {"b": [{"c": null}]}})"},
        {"[1,[2,[3,[4]]],{\"k\":[]}]", "[1, [2, [3, [4]]], {\"k\": []}]"},
        {"[true,false,null]", "[true, false, null]"},
        {"\"/\"", "\"/\""},
    };
    Document document;
    for (const auto& [text, expected] : cases) {
        const bool ok = parse(document, text);
        CHECK(ok);
        if (!ok) continue;
        CHECK(document.error().code == Errc::ok);
        CHECK_TEXT(printed(document.root()), expected);
    }
    std::printf("  reader: %zu accepted texts print as Python prints them\n", std::size(cases));
}

void reader_rejects() {
    struct Case {
        std::string_view text;
        Errc code;
        size_t offset;
    };
    static constexpr Case cases[] = {
        {"", Errc::unexpected_end, 0},
        {" ", Errc::unexpected_end, 1},
        {"\n\t ", Errc::unexpected_end, 3},
        {"[", Errc::unexpected_end, 1},
        {"[1", Errc::unexpected_end, 2},
        {"[1,", Errc::unexpected_end, 3},
        {"[1,]", Errc::expected_value, 3},
        {"[,1]", Errc::expected_value, 1},
        {"[1,,2]", Errc::expected_value, 3},
        {"[1 2]", Errc::expected_comma_or_bracket, 3},
        {"[1:2]", Errc::expected_comma_or_bracket, 2},
        {"[1}", Errc::expected_comma_or_bracket, 2},
        {"{", Errc::unexpected_end, 1},
        {"{\"a\"", Errc::unexpected_end, 4},
        {"{\"a\":", Errc::unexpected_end, 5},
        {"{\"a\":1", Errc::unexpected_end, 6},
        {"{\"a\":1,", Errc::unexpected_end, 7},
        {"{\"a\":1,}", Errc::expected_key, 7},
        {"{,}", Errc::expected_key, 1},
        {"{a:1}", Errc::expected_key, 1},
        {"{1:2}", Errc::expected_key, 1},
        {"{'a':1}", Errc::expected_key, 1},
        {"{null:1}", Errc::expected_key, 1},
        {"{]", Errc::expected_key, 1},
        {"{\"a\" 1}", Errc::expected_colon, 5},
        {"{\"a\"}", Errc::expected_colon, 4},
        {"{\"a\",1}", Errc::expected_colon, 4},
        {"{\"a\":}", Errc::expected_value, 5},
        {"{\"a\":1 \"b\":2}", Errc::expected_comma_or_brace, 7},
        {"{\"a\":1]", Errc::expected_comma_or_brace, 6},
        {"{\"a\":1:2}", Errc::expected_comma_or_brace, 6},
        {"]", Errc::expected_value, 0},
        {"}", Errc::expected_value, 0},
        {"[}", Errc::expected_value, 1},
        {",", Errc::expected_value, 0},
        {":", Errc::expected_value, 0},
        {"'a'", Errc::expected_value, 0},
        {"// x\n1", Errc::expected_value, 0},
        {"/* x */1", Errc::expected_value, 0},
        {"[1, /* x */ 2]", Errc::expected_value, 4},
        {"\x0c[]", Errc::expected_value, 0},
        {"\xC2\xA0[]", Errc::expected_value, 0},
        {"\xFF", Errc::expected_value, 0},
        {"\xEF\xBB\xBF", Errc::unexpected_end, 3},
        {"\xEF\xBB\xBF\xEF\xBB\xBF[]", Errc::expected_value, 3},
        {"1 2", Errc::trailing_characters, 2},
        {"[] []", Errc::trailing_characters, 3},
        {"{}x", Errc::trailing_characters, 2},
        {"[1]]", Errc::trailing_characters, 3},
        {"[1],", Errc::trailing_characters, 3},
        {"\"a\" \"b\"", Errc::trailing_characters, 4},
        {"[1]\xFF", Errc::trailing_characters, 3},
        {"[1]\xEF\xBB\xBF", Errc::trailing_characters, 3},
        {"null\x00"sv, Errc::trailing_characters, 4},
        {"nul", Errc::invalid_literal, 0},
        {"n", Errc::invalid_literal, 0},
        {"tru", Errc::invalid_literal, 0},
        {"fals", Errc::invalid_literal, 0},
        {"nulL", Errc::invalid_literal, 0},
        {"[true,fAlse]", Errc::invalid_literal, 6},
        {"truee", Errc::trailing_characters, 4},
        {"True", Errc::expected_value, 0},
        {"None", Errc::expected_value, 0},
        {"NaN", Errc::expected_value, 0},
        {"Infinity", Errc::expected_value, 0},
        {"-Infinity", Errc::invalid_number, 1},
        {"undefined", Errc::expected_value, 0},
        {"+1", Errc::expected_value, 0},
        {".5", Errc::expected_value, 0},
        {"-", Errc::invalid_number, 1},
        {"-x", Errc::invalid_number, 1},
        {"- 1", Errc::invalid_number, 1},
        {"--1", Errc::invalid_number, 1},
        {"01", Errc::invalid_number, 1},
        {"-01", Errc::invalid_number, 2},
        {"00", Errc::invalid_number, 1},
        {"1.", Errc::invalid_number, 2},
        {"1.e5", Errc::invalid_number, 2},
        {"[1.]", Errc::invalid_number, 3},
        {"1e", Errc::invalid_number, 2},
        {"1e+", Errc::invalid_number, 3},
        {"1e-]", Errc::invalid_number, 3},
        {"1E", Errc::invalid_number, 2},
        {"0.e1", Errc::invalid_number, 2},
        {"1e5.5", Errc::trailing_characters, 3},
        {"1.2.3", Errc::trailing_characters, 3},
        {"0x10", Errc::trailing_characters, 1},
        {"1_000", Errc::trailing_characters, 1},
        {"1,000", Errc::trailing_characters, 1},
        {"1f", Errc::trailing_characters, 1},
        {"[0x10]", Errc::expected_comma_or_bracket, 2},
        {"1e999", Errc::number_out_of_range, 0},
        {"[-1e999]", Errc::number_out_of_range, 1},
        {"1.7976931348623159e308", Errc::number_out_of_range, 0},
        {"1e99999999999999999999", Errc::number_out_of_range, 0},
        {"\"", Errc::unterminated_string, 0},
        {"\"abc", Errc::unterminated_string, 0},
        {"[\"abc", Errc::unterminated_string, 1},
        {"\"abc\\", Errc::unterminated_string, 0},
        {"\"abc\\\"", Errc::unterminated_string, 0},
        {"{\"abc", Errc::unterminated_string, 1},
        {"\"0123456789abcdef0123456789abcdef", Errc::unterminated_string, 0},
        {"\"\\u12", Errc::unterminated_string, 0},
        {"\"\\x\"", Errc::invalid_escape, 1},
        {"\"ab\\q\"", Errc::invalid_escape, 3},
        {"\"\\'\"", Errc::invalid_escape, 1},
        {"\"\\0\"", Errc::invalid_escape, 1},
        {"\"\\U0041\"", Errc::invalid_escape, 1},
        {"\"\\\n\"", Errc::invalid_escape, 1},
        {"\"\\u12\"", Errc::invalid_unicode_escape, 1},
        {"\"\\uZZZZ\"", Errc::invalid_unicode_escape, 1},
        {"\"\\u00g0\"", Errc::invalid_unicode_escape, 1},
        {"\"\\u 041\"", Errc::invalid_unicode_escape, 1},
        {"\"\\u+041\"", Errc::invalid_unicode_escape, 1},
        {"\"\\ud83d\\uZZZZ\"", Errc::invalid_unicode_escape, 7},
        {"\"\\ud83d\\ude0\"", Errc::invalid_unicode_escape, 7},
        {"\"a\nb\"", Errc::control_character, 2},
        {"\"\t\"", Errc::control_character, 1},
        {"\"\x00\""sv, Errc::control_character, 1},
        {"\"\x1f\"", Errc::control_character, 1},
        {"\"0123456789abcdef0123456789\rx\"", Errc::control_character, 27},
        {"{\"a\tb\":1}", Errc::control_character, 3},
        {"\"\xFF\"", Errc::invalid_utf8, 1},
        {"\"\x80\"", Errc::invalid_utf8, 1},
        {"\"\xC3\"", Errc::invalid_utf8, 1},
        {"\"\xC0\x80\"", Errc::invalid_utf8, 1},
        {"\"\xC1\xBF\"", Errc::invalid_utf8, 1},
        {"\"\xE0\x9F\xBF\"", Errc::invalid_utf8, 1},
        {"\"\xED\xA0\x80\"", Errc::invalid_utf8, 1},
        {"\"\xED\xBF\xBF\"", Errc::invalid_utf8, 1},
        {"\"\xF0\x8F\xBF\xBF\"", Errc::invalid_utf8, 1},
        {"\"\xF4\x90\x80\x80\"", Errc::invalid_utf8, 1},
        {"\"\xF5\x80\x80\x80\"", Errc::invalid_utf8, 1},
        {"\"\xC3\xA9\xC3\"", Errc::invalid_utf8, 3},
        {"\"ab\xE4\xB8", Errc::invalid_utf8, 3},
        {"\"ab\xE4\xB8\"", Errc::invalid_utf8, 3},
        {"\"\\n\xE4\xB8\xAD\xFF\"", Errc::invalid_utf8, 6},
        {"\"0123456789abcdefg\xF0\x9F\x98\"", Errc::invalid_utf8, 18},
    };
    Document document;
    for (const Case& c : cases) {
        const bool ok = parse(document, c.text);
        CHECK(!ok);
        CHECK(document.root().is_null());
        CHECK(document.error().code == c.code);
        CHECK(document.error().offset == c.offset);
        if (document.error().code != c.code || document.error().offset != c.offset) {
            std::printf("      got '%s' at %zu, expected '%s' at %zu\n", message(document.error().code),
                        document.error().offset, message(c.code), c.offset);
        }
        CHECK(std::strlen(message(document.error().code)) > 5);
    }
    std::printf("  reader: %zu malformed texts rejected, each with the expected reason and byte offset\n",
                std::size(cases));
}

void reader_values() {
    Document document;
    const std::string_view request =
        R"({"model":"qwen4","messages":[{"role":"user","content":"hi"},{"role":"tool","content":"a\nb"}],)"
        R"("temperature":0.7,"max_tokens":100,"stream":true,"stop":null,"seed":18446744073709551615})";
    CHECK(parse(document, request));
    const Value& root = document.root();
    CHECK(root.type() == Type::object && root.is_object() && root.size() == 7);
    CHECK(root["model"].as_string() == "qwen4" && root["model"].type() == Type::string);
    CHECK(root["messages"].is_array() && root["messages"].size() == 2 && root["messages"].type() == Type::array);
    CHECK(root["messages"][0]["role"].as_string() == "user");
    CHECK(root["messages"][1]["content"].as_string() == "a\nb");
    CHECK(root["temperature"].is_number() && root["temperature"].is_real() && !root["temperature"].is_integer());
    CHECK(root["temperature"].as_double() == 0.7 && root["temperature"].as_int64() == 0);
    CHECK(root["max_tokens"].is_int64() && root["max_tokens"].is_integer() && root["max_tokens"].as_int64() == 100);
    CHECK(root["max_tokens"].as_double() == 100.0 && root["max_tokens"].type() == Type::number);
    CHECK(root["stream"].is_bool() && root["stream"].as_bool() && root["stream"].type() == Type::boolean);
    CHECK(root["stop"].is_null() && root["stop"].type() == Type::null && root.find("stop") != nullptr);
    CHECK(root.find("nothing") == nullptr && root["nothing"].is_null());
    // an integer beyond int64 keeps its digits and still has a double
    const Value& seed = root["seed"];
    CHECK(seed.is_integer() && !seed.is_int64() && seed.as_int64() == 0);
    CHECK(seed.integer_text() == "18446744073709551615" && seed.as_double() == 18446744073709551616.0);
    // the wrong question gets the neutral answer, and lookups chain through what is not there
    CHECK(root["nothing"]["deeper"][5]["x"].as_string().empty());
    CHECK(root["model"].size() == 0 && root["model"].items().empty() && root["model"].members().empty());
    CHECK(root["model"].find("x") == nullptr && root["model"][0].is_null() && !root["model"].as_bool());
    CHECK(root["messages"][2].is_null() && root["messages"]["role"].is_null() && root[0].is_null());
    CHECK(root["stream"].as_string().empty() && root["stream"].as_double() == 0.0);
    CHECK(root["max_tokens"].integer_text().empty() && root["temperature"].integer_text().empty());
    // members keep the order of the text
    static constexpr std::string_view keys[] = {"model", "messages", "temperature", "max_tokens", "stream", "stop", "seed"};
    size_t index = 0;
    for (const auto& [key, value] : root.members()) {
        CHECK(index < std::size(keys) && key == keys[index]);
        CHECK(&value == root.find(key));
        ++index;
    }
    CHECK(index == 7);

    // a string without escapes is a view into the text; with an escape it lives in the arena
    const std::string_view strings = guarded().place(R"(["plain text, no escape","one\tescape","caf\u00e9","\ud83d"])");
    CHECK(document.parse(strings));
    const auto inside = [&](std::string_view s) { return s.data() >= strings.data() && s.data() < strings.data() + strings.size(); };
    CHECK(inside(document.root()[0].as_string()) && document.root()[0].as_string() == "plain text, no escape");
    CHECK(!inside(document.root()[1].as_string()) && document.root()[1].as_string() == "one\tescape");
    CHECK(document.root()[2].as_string() == "caf\xC3\xA9");
    CHECK(document.root()[3].as_string() == "\xEF\xBF\xBD");   // a lone surrogate: U+FFFD
    CHECK(document.root().items().size() == 4);

    CHECK(parse(document, R"("a\u0000b")"));
    CHECK(document.root().as_string() == "a\0b"sv);

    // numbers
    CHECK(parse(document, "-0") && document.root().is_int64() && document.root().as_int64() == 0);
    CHECK(parse(document, "-0.0") && document.root().is_real() && std::signbit(document.root().as_double()));
    CHECK(parse(document, "-1e-400") && document.root().as_double() == 0.0 && std::signbit(document.root().as_double()));
    CHECK(parse(document, "9223372036854775807") && document.root().as_int64() == INT64_MAX);
    CHECK(parse(document, "-9223372036854775808") && document.root().as_int64() == INT64_MIN);
    CHECK(parse(document, "9223372036854775808") && !document.root().is_int64() && document.root().is_integer());
    CHECK(parse(document, "-9223372036854775809") && document.root().integer_text() == "-9223372036854775809");
    CHECK(document.root().as_double() == -9223372036854775808.0);
    CHECK(parse(document, "5e-324") && document.root().as_double() == std::numeric_limits<double>::denorm_min());
    CHECK(parse(document, "1.7976931348623158e308") && document.root().as_double() == std::numeric_limits<double>::max());
    CHECK(parse(document, "0.1") && document.root().as_double() == 0.1);
    CHECK(parse(document, "123456789012345678") && document.root().as_int64() == 123456789012345678);
    CHECK(parse(document, "1e2") && document.root().is_real() && document.root().as_double() == 100.0);
    CHECK(parse(document, "9007199254740993.0") && document.root().as_double() == 9007199254740992.0);

    // a key that comes again: first place, last value, like a Python dict - for few members and for many
    CHECK(parse(document, R"({"a":1,"b":2,"a":3,"c":4,"b":5})"));
    CHECK(document.root().size() == 3 && document.root()["a"].as_int64() == 3 && document.root()["b"].as_int64() == 5);
    CHECK(document.root().members()[0].key == "a" && document.root().members()[1].key == "b" &&
          document.root().members()[2].key == "c");
    std::string many = "{";
    for (int i = 0; i < 200; ++i) many += "\"key" + std::to_string(i % 150) + "\":" + std::to_string(i) + ",";
    many.back() = '}';
    CHECK(parse(document, many));
    CHECK(document.root().size() == 150);
    bool in_order = true;
    for (size_t i = 0; i < document.root().size(); ++i) {
        const Member& member = document.root().members()[i];
        in_order = in_order && member.key == "key" + std::to_string(i) &&
                   member.value.as_int64() == static_cast<int64_t>(i < 50 ? i + 150 : i);
    }
    CHECK(in_order);

    // made by hand
    CHECK(Value().is_null() && Value::boolean(true).as_bool() && !Value::boolean(false).as_bool());
    CHECK(Value::integer(-5).as_int64() == -5 && Value::integer(-5).as_double() == -5.0);
    CHECK(Value::real(2.5).as_double() == 2.5 && Value::string("x").as_string() == "x");
    static constexpr Value pair[] = {Value::integer(1), Value::string("two")};
    CHECK(Value::array(pair).size() == 2 && Value::array(pair)[1].as_string() == "two");

    // positions for error replies
    const std::string_view lines = "ab\ncd\n\xC3\xA9\xE4\xB8\xADx";
    CHECK(locate(lines, 0).line == 1 && locate(lines, 0).column == 1);
    CHECK(locate(lines, 4).line == 2 && locate(lines, 4).column == 2);
    CHECK(locate(lines, 11).line == 3 && locate(lines, 11).column == 3);
    CHECK(locate(lines, 999).line == 3 && locate(lines, 999).column == 4);
    std::printf("  reader: values, lookups, neutral answers, views into the text, repeated keys, positions\n");
}

void reader_limits() {
    Document document;
    const auto nested = [](size_t depth, std::string_view open, std::string_view close) {
        std::string text;
        for (size_t i = 0; i < depth; ++i) text += open;
        for (size_t i = 0; i < depth; ++i) text += close;
        return text;
    };
    CHECK(parse(document, nested(256, "[", "]")));
    CHECK(!parse(document, nested(257, "[", "]")) && document.error().code == Errc::too_deep && document.error().offset == 256);
    CHECK(parse(document, nested(255, "{\"a\":", "}").insert(255 * 5, "{}")));
    CHECK(!parse(document, nested(256, "{\"a\":", "}").insert(256 * 5, "{}")) && document.error().code == Errc::too_deep);
    CHECK(parse(document, "[[[]]]", {.max_depth = 3}));
    CHECK(!parse(document, "[[[[]]]]", {.max_depth = 3}) && document.error().code == Errc::too_deep && document.error().offset == 3);
    CHECK(parse(document, "17", {.max_depth = 0}));
    CHECK(!parse(document, "[]", {.max_depth = 0}) && document.error().code == Errc::too_deep);
    // the hard bound holds whatever is asked for
    CHECK(parse(document, nested(kMaxDepth, "[", "]"), {.max_depth = 1u << 30}));
    std::string out;
    CHECK(dump(document.root(), out) == Errc::ok && out == nested(kMaxDepth, "[", "]"));
    CHECK(!parse(document, nested(kMaxDepth + 1, "[", "]"), {.max_depth = 1u << 30}) && document.error().code == Errc::too_deep);
    CHECK(!parse(document, std::string(100000, '['), {.max_depth = 1u << 30}) && document.error().code == Errc::too_deep);

    // nodes: array elements, keys and member values
    CHECK(parse(document, "[1,2,3]", {.max_nodes = 3}));
    CHECK(!parse(document, "[1,2,3,4]", {.max_nodes = 3}) && document.error().code == Errc::too_many_nodes);
    CHECK(!parse(document, "[1,2,3,4,5,6,7,8]", {.max_nodes = 3}) && document.error().code == Errc::too_many_nodes);
    CHECK(parse(document, "{\"a\":1}", {.max_nodes = 2}));
    CHECK(!parse(document, "{\"a\":1}", {.max_nodes = 1}) && document.error().code == Errc::too_many_nodes);
    CHECK(parse(document, "[[1],[2]]", {.max_nodes = 4}));
    CHECK(!parse(document, "[[1],[2]]", {.max_nodes = 3}) && document.error().code == Errc::too_many_nodes);
    CHECK(parse(document, "[]", {.max_nodes = 0}) && parse(document, "\"x\"", {.max_nodes = 0}));
    CHECK(!parse(document, "[1]", {.max_nodes = 0}) && document.error().code == Errc::too_many_nodes);
    std::string wide = "[";
    for (int i = 0; i < 5000; ++i) wide += "[],{},";
    wide += "0]";
    CHECK(parse(document, wide, {.max_nodes = 10001}) && document.root().size() == 10001);
    CHECK(!parse(document, wide, {.max_nodes = 10000}) && document.error().code == Errc::too_many_nodes);

    // one document, many texts: the arena is kept, and it is given back on request
    Document reused;
    CHECK(reused.capacity() == 0 && reused.root().is_null());
    CHECK(reused.parse(wide));
    const size_t capacity = reused.capacity();
    CHECK(capacity >= wide.size());
    CHECK(reused.parse("[1,2]") && reused.capacity() == capacity && reused.root().size() == 2);
    CHECK(!reused.parse("[1,") && reused.capacity() == capacity && reused.root().is_null());
    CHECK(reused.parse("{\"k\":\"v\"}") && reused.root()["k"].as_string() == "v");
    const std::string_view kept = "{\"k\":[1,2,3]}";
    CHECK(reused.parse(kept));
    Document moved(std::move(reused));
    CHECK(moved.root()["k"].size() == 3 && moved.capacity() == capacity);
    CHECK(reused.root().is_null() && reused.capacity() == 0);
    reused = std::move(moved);
    CHECK(reused.root()["k"][2].as_int64() == 3 && moved.root().is_null());
    reused.release();
    CHECK(reused.capacity() == 0 && reused.root().is_null());
    CHECK(reused.parse("[true]") && reused.root()[0].as_bool());
    std::printf("  reader: depth limit (256, at most %u), node limit, reuse, move and release of the arena\n", kMaxDepth);
}

// ---- the printer --------------------------------------------------------------------------------------------

// The escaping rules written down a second time, one byte at a time and with its own UTF-8 decoder, as the
// reference for the two fast escapers.
std::string reference_escape(std::string_view text, bool ascii) {
    std::string out;
    char unit[8];
    const auto unicode = [&](unsigned code) {
        std::snprintf(unit, sizeof unit, "\\u%04x", code);
        out += unit;
    };
    for (size_t i = 0; i < text.size();) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        if (c < 0x80 || !ascii) {
            switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20 || (ascii && c == 0x7F)) unicode(c);
                else out += static_cast<char>(c);
            }
            ++i;
            continue;
        }
        // decode one sequence the textbook way: length from the lead byte, then range checks on the code point
        const size_t length = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 0;
        static constexpr unsigned smallest[] = {0, 0, 0x80, 0x800, 0x10000};
        unsigned code = length == 4 ? c & 0x07u : length == 3 ? c & 0x0Fu : c & 0x1Fu;
        bool valid = length != 0 && c < 0xF8 && i + length <= text.size();
        for (size_t k = 1; valid && k < length; ++k) {
            const unsigned char next = static_cast<unsigned char>(text[i + k]);
            valid = (next & 0xC0) == 0x80;
            code = code << 6 | (next & 0x3Fu);
        }
        valid = valid && code >= smallest[length] && code <= 0x10FFFF && !(code >= 0xD800 && code <= 0xDFFF);
        if (!valid) {
            unicode(0xFFFD);
            ++i;
        } else if (code < 0x10000) {
            unicode(code);
            i += length;
        } else {
            unicode(0xD800 + ((code - 0x10000) >> 10));
            unicode(0xDC00 + ((code - 0x10000) & 0x3FF));
            i += length;
        }
    }
    return out;
}

void escapers() {
    test::Random random(1);
    const test::Guarded& memory = guarded();
    size_t texts = 0;
    for (int round = 0; round < 60000; ++round) {
        const bool valid_utf8 = round % 3 != 0;
        const std::string text = test::random_text(random, random.below(round % 50 == 0 ? 300 : 70), valid_utf8);
        std::snprintf(test::context, sizeof test::context, "escaping %s", test::printable(text, 100).c_str());
        const std::string_view source = memory.place(text);   // reading past the text faults ...
        // ... and so does writing past the bound: the destination ends at the page behind as well
        static const test::Guarded destination(1 << 16);
        char* const dst = destination.tail(escape_bound(text.size()));
        char* end = escape(dst, source);
        CHECK(static_cast<size_t>(end - dst) <= text.size() * 6);
        CHECK_TEXT(std::string_view(dst, static_cast<size_t>(end - dst)), reference_escape(text, false));
        end = escape_ascii(dst, source);
        CHECK(static_cast<size_t>(end - dst) <= text.size() * 6);
        CHECK_TEXT(std::string_view(dst, static_cast<size_t>(end - dst)), reference_escape(text, true));
        ++texts;
    }
    // every byte alone, and every byte in front of and behind a block of plain text
    for (unsigned byte = 0; byte < 256; ++byte) {
        for (const size_t before : {size_t{0}, size_t{5}, size_t{15}, size_t{16}, size_t{17}, size_t{33}}) {
            const std::string text = std::string(before, 'x') + static_cast<char>(byte) + std::string(before / 2, 'y');
            char buffer[512];
            char* end = escape(buffer, text);
            CHECK_TEXT(std::string_view(buffer, static_cast<size_t>(end - buffer)), reference_escape(text, false));
            end = escape_ascii(buffer, text);
            CHECK_TEXT(std::string_view(buffer, static_cast<size_t>(end - buffer)), reference_escape(text, true));
            ++texts;
        }
    }
    CHECK(reference_escape("a\"b\\c\n\x01\x7f\xC3\xA9\xF0\x9F\x98\x80", true) == R"(a\"b\\c\n\u0001\u007f\u00e9\ud83d\ude00)");
    CHECK(reference_escape("a\"b\\c\n\x01\x7f\xC3\xA9", false) == "a\\\"b\\\\c\\n\\u0001\x7f\xC3\xA9");
    std::printf("  escapers: %zu texts, valid and broken UTF-8, equal to a byte-by-byte reference in both modes\n", texts);
}

void printer() {
    static constexpr Value items[] = {Value::integer(1), Value::string("x"), Value::real(1.5), Value(), Value::boolean(false)};
    static constexpr Member inner[] = {{"k", Value::boolean(true)}};
    const Member members[] = {{"a", Value::array(items)}, {"b", Value::object({})}, {"c", Value::array({})}, {"d", Value::object(inner)}};
    const Value tree = Value::object(members);

    CHECK_TEXT(printed(tree), R"({"a": [1, "x", 1.5, null, false], "b": {}, "c": [], "d": {"k": true}})");
    CHECK_TEXT(printed(tree, {.item_separator = ",", .key_separator = ":"}), R"({"a":[1,"x",1.5,null,false],"b":{},"c":[],"d":{"k":true}})");
    CHECK_TEXT(printed(tree, {.indent = "  "}),
               "{\n  \"a\": [\n    1,\n    \"x\",\n    1.5,\n    null,\n    false\n  ],\n  \"b\": {},\n  \"c\": [],\n  \"d\": {\n    \"k\": true\n  }\n}");
    CHECK_TEXT(printed(tree, {.indent = ""}),
               "{\n\"a\": [\n1,\n\"x\",\n1.5,\nnull,\nfalse\n],\n\"b\": {},\n\"c\": [],\n\"d\": {\n\"k\": true\n}\n}");
    CHECK_TEXT(printed(tree, {.item_separator = ", ", .indent = "\t"}),
               "{\n\t\"a\": [\n\t\t1, \n\t\t\"x\", \n\t\t1.5, \n\t\tnull, \n\t\tfalse\n\t], \n\t\"b\": {}, \n\t\"c\": [], \n\t\"d\": {\n\t\t\"k\": true\n\t}\n}");
    CHECK_TEXT(printed(tree, {.item_separator = " ; ", .key_separator = " => "}),
               R"({"a" => [1 ; "x" ; 1.5 ; null ; false] ; "b" => {} ; "c" => [] ; "d" => {"k" => true}})");
    CHECK_TEXT(printed(Value()), "null");
    CHECK_TEXT(printed(Value::array({}), {.indent = "  "}), "[]");
    CHECK_TEXT(printed(Value::object({}), {.indent = "  "}), "{}");

    // both escape modes, keys included
    const Member odd[] = {{"k\xC3\xA9\n", Value::string("\xC3\xA9\x7f\xE4\xB8\xAD\xF0\x9F\x98\x80\"\\\n\x01")}};
    CHECK_TEXT(printed(Value::object(odd)), R"({"k\u00e9\n": "\u00e9\u007f\u4e2d\ud83d\ude00\"\\\n\u0001"})");
    CHECK_TEXT(printed(Value::object(odd), {.ensure_ascii = false}),
               "{\"k\xC3\xA9\\n\": \"\xC3\xA9\x7f\xE4\xB8\xAD\xF0\x9F\x98\x80\\\"\\\\\\n\\u0001\"}");
    // a string made by hand need not be UTF-8: no fault, replacement characters in the ASCII form
    CHECK_TEXT(printed(Value::string("a\xFF\xC3")), R"("a\ufffd\ufffd")");
    CHECK_TEXT(printed(Value::string("a\xFF\xC3"), {.ensure_ascii = false}), "\"a\xFF\xC3\"");

    // strings longer than one step of the printer, with a multi-byte character across every step boundary
    for (const std::string_view unit : {"\xC3\xA9"sv, "\xE4\xB8\xAD"sv, "\xF0\x9F\x98\x80"sv, "\\"sv, "a"sv}) {
        for (size_t shift = 0; shift < 5; ++shift) {
            std::string text(shift, 'x');
            while (text.size() < 9000) text += unit;
            const Value value = Value::string(text);
            CHECK_TEXT(printed(value), "\"" + reference_escape(text, true) + "\"");
            CHECK_TEXT(printed(value, {.ensure_ascii = false}), "\"" + reference_escape(text, false) + "\"");
        }
    }

    // appends; on failure the string is as before
    std::string out = "prompt: ";
    CHECK(dump(tree, out, {.item_separator = ",", .key_separator = ":"}) == Errc::ok);
    CHECK_TEXT(out, R"(prompt: {"a":[1,"x",1.5,null,false],"b":{},"c":[],"d":{"k":true}})");
    for (const double bad : {std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
                             std::numeric_limits<double>::quiet_NaN()}) {
        const Value list[] = {Value::string(std::string_view("long enough to be flushed")), Value::real(bad)};
        out = "kept";
        CHECK(dump(Value::array(list), out) == Errc::non_finite_number && out == "kept");
        CHECK(dump(Value::real(bad), out, {.indent = "  "}) == Errc::non_finite_number && out == "kept");
    }
    // nesting made by hand: kMaxDepth levels print, one more is refused
    std::vector<Value> chain(kMaxDepth + 2);
    chain[kMaxDepth + 1] = Value::integer(7);
    for (size_t i = kMaxDepth + 1; i-- > 0;) chain[i] = Value::array({&chain[i + 1], 1});
    out = "kept";
    CHECK(dump(chain[0], out) == Errc::too_deep && out == "kept");
    out.clear();
    CHECK(dump(chain[1], out) == Errc::ok && out == std::string(kMaxDepth, '[') + "7" + std::string(kMaxDepth, ']'));
    CHECK(std::strlen(message(Errc::non_finite_number)) > 5 && std::strlen(message(Errc::too_deep)) > 5);
    std::printf("  printer: separators, indent, both escape modes, long strings, infinities and NaN refused, depth bound\n");
}

// ---- the writer ---------------------------------------------------------------------------------------------

void write_event(Writer& w, std::string_view text) {
    w.begin_object();
    w.key("id").string("chatcmpl-7f3a");
    w.key("created").integer(1765142400);
    w.key("choices").begin_array().begin_object();
    w.key("index").unsigned_integer(0);
    w.key("delta").begin_object().key("content").string(text).end_object();
    w.key("logprob").number(-0.25);
    w.key("done").boolean(false).key("stop").null();
    w.end_object().end_array();
    w.key("usage").raw("{\"n\":1}");
    w.end_object();
}

void writer() {
    char buffer[1024];
    Writer w(buffer, sizeof buffer);
    w.begin_object().key("a").integer(1).key("b").begin_array();
    w.string("x\n\"y\"").number(2.5).boolean(true).boolean(false).null();
    w.unsigned_integer(18446744073709551615ull).integer(INT64_MIN).integer(INT64_MAX).integer(0).integer(-1);
    w.raw("{\"r\":[]}").begin_array().end_array().begin_object().end_object().end_array();
    w.key("c\t").begin_object().key("d").begin_array().begin_array().end_array().end_array().end_object();
    w.key("e").number(1e16).key("f").number(-0.0).key("g").number(1e-7).end_object();
    CHECK(w.ok());
    CHECK_TEXT(w.view(), R"({"a":1,"b":["x\n\"y\"",2.5,true,false,null,18446744073709551615,-9223372036854775808,)"
                         R"(9223372036854775807,0,-1,{"r":[]},[],{}],"c\t":{"d":[[]]},"e":1e+16,"f":-0.0,"g":1e-07})");
    CHECK(w.size() == w.view().size() && w.data() == buffer);
    Document document;
    CHECK(document.parse(w.view()) && document.root()["b"][0].as_string() == "x\n\"y\"");
    CHECK(document.root()["c\t"]["d"][0].is_array() && document.root()["e"].as_double() == 1e16);

    // a prepared fragment around the part that changes
    w.reset();
    CHECK(w.size() == 0 && w.ok());
    w.append("data: {\"delta\":").string("hi \xF0\x9F\x98\x80").append("}\n\n");
    CHECK(w.ok());
    CHECK_TEXT(w.view(), "data: {\"delta\":\"hi \xF0\x9F\x98\x80\"}\n\n");
    w.reset();
    w.begin_array().integer(1).append(",2,").integer(3).end_array();
    CHECK_TEXT(w.view(), "[1,2,3]");

    // what JSON cannot say fails, and a failed writer stays failed
    for (const double bad : {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
        w.reset();
        w.begin_array().number(bad);
        CHECK(!w.ok());
        const size_t size = w.size();
        w.integer(1).string("x").end_array().append("tail").raw("1").null().boolean(true).begin_object().key("k");
        CHECK(!w.ok() && w.size() == size);
    }
    w.reset();
    CHECK(w.ok());

    // The text fits exactly when the buffer is at least as large as the text: every capacity from nothing to
    // more than enough, each time with the buffer's end against an inaccessible page.
    static const test::Guarded memory(1 << 16);
    size_t sweeps = 0;
    for (const std::string_view text :
         {""sv, "a"sv, "Hello"sv, " the\n"sv, "\"quoted\" \\ back"sv, "0123456789abcde"sv, "0123456789abcdef"sv,
          "0123456789abcdefg"sv, "\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c\x0d\x0e\x0f\x10\x11\x12"sv,
          "A line of source code:\n\tif (a < b && c[\"k\"] != '\\\\') { return \"x\"; }\n"sv,
          "caf\xC3\xA9 \xE4\xB8\xAD\xE6\x96\x87 \xF0\x9F\x98\x80 and more text behind it to cross a block"sv}) {
        char big[2048];
        Writer reference(big, sizeof big);
        write_event(reference, text);
        CHECK(reference.ok());
        const std::string expected(reference.view());
        CHECK(document.parse(expected) && document.root()["choices"][0]["delta"]["content"].as_string() == text);
        for (size_t capacity = 0; capacity <= expected.size() + 40; ++capacity) {
            std::snprintf(test::context, sizeof test::context, "writing an event into %zu bytes", capacity);
            Writer tight(memory.tail(capacity), capacity);
            write_event(tight, text);
            CHECK(tight.ok() == (capacity >= expected.size()));
            CHECK(tight.size() <= capacity);
            if (tight.ok()) CHECK(tight.view() == expected);
            else CHECK(std::string_view(expected).substr(0, tight.size()) == tight.view());   // cut, never garbled
            ++sweeps;
        }
    }
    // a long string into a buffer that is large enough, but not for the worst case of its escapes
    test::Random random(2);
    for (int round = 0; round < 300; ++round) {
        const std::string text = test::random_text(random, 200 + random.below(3000), true);
        const std::string expected = "\"" + reference_escape(text, false) + "\"";
        for (const size_t capacity : {expected.size(), expected.size() - 1, expected.size() + 1, expected.size() + 50,
                                      expected.size() / 2, expected.size() * 2}) {
            Writer tight(memory.tail(capacity), capacity);
            tight.string(text);
            CHECK(tight.ok() == (capacity >= expected.size()));
            if (tight.ok()) CHECK_TEXT(tight.view(), expected);
            else CHECK(tight.size() <= capacity && std::string_view(expected).substr(0, tight.size()) == tight.view());
            ++sweeps;
        }
    }
    std::printf("  writer: all calls, commas, fragments, failure; %zu buffers of every size: fits exactly or fails\n", sweeps);
}

void numbers() {
    test::Random random(3);
    static const test::Guarded memory(4096);
    char* const dst = memory.tail(kNumberRoom);   // the documented room, with a page that faults behind it
    char expected[64];
    size_t count = 0;
    const auto check_unsigned = [&](uint64_t value) {
        std::snprintf(expected, sizeof expected, "%llu", static_cast<unsigned long long>(value));
        CHECK_TEXT(std::string_view(dst, static_cast<size_t>(write_uint(dst, value) - dst)), expected);
        ++count;
    };
    const auto check_signed = [&](int64_t value) {
        std::snprintf(expected, sizeof expected, "%lld", static_cast<long long>(value));
        CHECK_TEXT(std::string_view(dst, static_cast<size_t>(write_int(dst, value) - dst)), expected);
        ++count;
    };
    uint64_t power = 1;
    for (int digits = 1; digits <= 20; ++digits) {   // around every power of ten
        for (const uint64_t value : {power - 1, power, power + 1, power * 9, power * 5 + 7}) {
            check_unsigned(value);
            check_signed(static_cast<int64_t>(value));
            check_signed(static_cast<int64_t>(0 - value));
        }
        if (digits < 20) power *= 10;
    }
    for (const uint64_t value : {uint64_t{0}, uint64_t{1}, UINT64_MAX, UINT64_MAX - 1, uint64_t{1} << 63, uint64_t{1} << 32}) check_unsigned(value);
    for (const int64_t value : {INT64_MIN, INT64_MIN + 1, INT64_MAX, int64_t{-1}, int64_t{0}}) check_signed(value);
    for (int i = 0; i < 200000; ++i) {
        const uint64_t value = random.next() >> random.below(64);
        check_unsigned(value);
        check_signed(static_cast<int64_t>(random.next()) >> random.below(64));
    }

    // doubles: Python's layout for known values (thousands more come from Python itself in the differential part) ...
    static constexpr std::pair<double, std::string_view> reprs[] = {
        {0.0, "0.0"},
        {-0.0, "-0.0"},
        {1.0, "1.0"},
        {-1.0, "-1.0"},
        {1.5, "1.5"},
        {0.1, "0.1"},
        {100.0, "100.0"},
        {123456.789, "123456.789"},
        {1e15, "1000000000000000.0"},
        {9999999999999998.0, "9999999999999998.0"},
        {1e16, "1e+16"},
        {1.2345678901234568e17, "1.2345678901234568e+17"},
        {1e22, "1e+22"},
        {1e100, "1e+100"},
        {1.7976931348623157e308, "1.7976931348623157e+308"},
        {0.001, "0.001"},
        {0.0001, "0.0001"},
        {0.00012345, "0.00012345"},
        {1e-5, "1e-05"},
        {1.5e-5, "1.5e-05"},
        {-2.5e-7, "-2.5e-07"},
        {1e-100, "1e-100"},
        {2.2250738585072014e-308, "2.2250738585072014e-308"},
        {5e-324, "5e-324"},
        {0.30000000000000004, "0.30000000000000004"},
        {1234567890123456.8, "1234567890123456.8"},
        {12345678901234567.0, "1.2345678901234568e+16"},
        {4.35, "4.35"},
        {1e21, "1e+21"},
        {123456789012.0, "123456789012.0"},
    };
    for (const auto& [value, repr] : reprs) {
        CHECK_TEXT(std::string_view(dst, static_cast<size_t>(write_double(dst, value) - dst)), repr);
        ++count;
    }
    // ... and for any double: at most 24 characters that read back as the same bits
    for (int i = 0; i < 300000; ++i) {
        uint64_t bits = random.next();
        if (i % 4 == 0) bits = (bits & 0x800FFFFFFFFFFFFFu) | static_cast<uint64_t>(random.below(2047)) << 52;
        double value;
        std::memcpy(&value, &bits, sizeof value);
        if (!std::isfinite(value)) continue;
        char* const end = write_double(dst, value);
        double back = 0;
        const auto result = std::from_chars(dst, end, back);
        CHECK(result.ec == std::errc() && result.ptr == end && std::memcmp(&back, &value, sizeof value) == 0);
        ++count;
    }
    CHECK(write_double(dst, std::numeric_limits<double>::infinity()) == dst);
    std::printf("  numbers: %zu integers and doubles written; doubles read back to the same bits\n", count);
}

}  // namespace

void test_conformance() {
    std::printf("conformance\n");
    reader_accepts();
    reader_rejects();
    reader_values();
    reader_limits();
    escapers();
    printer();
    writer();
    numbers();
}
