// speed.cpp - the measurements the server's design relies on, taken on this machine and printed: reading a
// 20 MB request that looks like a coding agent's, escaping long strings, writing one streaming event. Each
// number is the fastest of several runs on one thread. Three of them are requirements and fail the test when
// missed: 1 GB/s for reading, 1 GB/s for escaping, an event in well under a microsecond.
#include "src/json/json.h"
#include "src/json/writer.h"
#include "tests/json/check.h"

#include <charconv>
#include <cstring>
#include <memory>
#include <vector>

using namespace fp4::json;
using namespace std::string_view_literals;

namespace {

// ---- text that looks like what a coding agent sends ---------------------------------------------------------

constexpr std::string_view kWords[] = {
    "buffer", "count",  "index",   "result",  "value",   "offset", "length", "token", "state",  "config",
    "request", "response", "handler", "parser", "stream", "cache",  "node",   "slot",  "prompt", "model",
    "batch",  "logits", "sampler", "context", "message", "arena",  "writer", "reader", "limit", "error",
    "status", "name",   "path",    "data",    "size",    "begin",  "end",    "first", "last",   "next",
};

// {w} becomes a word, {n} a number. Quotes, backslashes and the occasional character outside ASCII are where
// real source code has them.
constexpr std::string_view kCode[] = {
    R"(#include <{w}>)",
    R"(static int {w}_{w}(const char* {w}, size_t {w}) {)",
    R"(    if ({w} == nullptr || {w} > {n}) return -1;)",
    R"(    for (size_t i = 0; i < {w}; ++i) {)",
    R"(        {w}[i] = static_cast<uint8_t>({w}[i] ^ 0x{n});)",
    R"(        if ({w}[i] == '\\' || {w}[i] == '"') ++{w};)",
    R"(    })",
    R"(    std::printf("{w}: %d of %zu {w}\n", {w}, {w});)",
    R"(    const std::string {w} = "C:\\Users\\{w}\\{w}.txt";)",
    R"(    return {w} + {n};)",
    R"(})",
    R"()",
    R"(    // {w} {w} {w}: see {w}() for the {w})",
    R"(    // {w}: größer als {n}, daher {w} → {w})",
    R"(    auto {w} = std::make_unique<{w}>({w}, {n});)",
    R"(    {w}.emplace_back({w}.{w}(), {w} * {n}, "{w}");)",
    R"(    throw std::runtime_error("{w} failed: " + std::to_string({w}));)",
    R"(def {w}(self, {w}, {w}=None):)",
    R"(    """{w} the {w} of {w}.""")",
    R"(    return {"{w}": {w}, "{w}": [{n}, {n}], "{w}": None})",
    R"(    # 计算 {w} 的总和，返回 {w})",
    R"(        self.{w}[{w}] = {w}.get("{w}", {n}))",
    R"(    if not {w} or len({w}) < {n}:)",
    R"(        raise ValueError(f"{w}: expected {w}, got {{{w}!r}}"))",
};

constexpr std::string_view kProse[] = {
    R"(The {w} keeps a {w} per {w}, so the {w} never has to grow while the {w} is read.)",
    R"(I'll change `{w}_{w}` to return the {w} instead of the {w}, then run the tests again.)",
    R"(- **{w}**: {n} ms for the {w}, {n} ms for the {w} – the {w} is the slow part)",
    R"(## {w} and {w})",
    R"(Now the {w} {w} fails with "{w} out of range" at {w} {n}; the {w} was off by one.)",
    R"(Das {w} ist jetzt {n} % schneller; die Prüfung der {w} läuft über alle {w}.)",
    R"(1. Read the {w}. 2. Check the {w} against the {w}. 3. Write the {w} back.)",
    R"()",
};

void expand(test::Random& random, std::string_view pattern, std::string& out) {
    for (size_t i = 0; i < pattern.size(); ++i) {
        if (pattern[i] == '{' && i + 2 < pattern.size() && pattern[i + 2] == '}' && (pattern[i + 1] == 'w' || pattern[i + 1] == 'n')) {
            if (pattern[i + 1] == 'w') out += kWords[random.below(std::size(kWords))];
            else out += std::to_string(random.below(random.below(2) != 0 ? 100 : 100000));
            i += 2;
        } else {
            out += pattern[i];
        }
    }
}

// A file of source code: lines, each ending in a line feed; one file in five is indented with tabs.
std::string source_file(test::Random& random, size_t lines) {
    std::string text;
    const bool tabs = random.below(5) == 0;
    std::string line;
    for (size_t i = 0; i < lines; ++i) {
        line.clear();
        expand(random, kCode[random.below(std::size(kCode))], line);
        size_t indent = 0;
        while (tabs && line.compare(indent * 4, 4, "    ") == 0) ++indent;
        text.append(indent, '\t').append(line, indent * 4).append("\n");
    }
    return text;
}

std::string prose(test::Random& random, size_t lines) {
    std::string text;
    for (size_t i = 0; i < lines; ++i) {
        expand(random, kProse[random.below(std::size(kProse))], text);
        text += '\n';
    }
    return text;
}

struct Request {
    std::string body;                    // the JSON text
    std::vector<std::string> contents;   // the content of every message, in order: what the reader must return
    size_t tool_calls = 0;
};

void write_tools(Writer& w, test::Random& random, size_t count) {
    w.key("tools").begin_array();
    for (size_t i = 0; i < count; ++i) {
        std::string description;
        expand(random, kProse[0], description);
        w.begin_object().key("type").string("function").key("function").begin_object();
        w.key("name").string(std::string(kWords[i % std::size(kWords)]) + "_" + std::to_string(i));
        w.key("description").string(description);
        w.key("parameters").begin_object().key("type").string("object").key("properties").begin_object();
        for (size_t p = 0; p < 4; ++p) {
            w.key(kWords[(i + p * 7) % std::size(kWords)]).begin_object();
            w.key("type").string(p % 2 == 0 ? "string" : "integer").key("description").string(description);
            if (p % 2 != 0) w.key("minimum").integer(0).key("maximum").integer(100000).key("default").number(0.5);
            w.end_object();
        }
        w.end_object().key("required").begin_array().string(kWords[i % std::size(kWords)]).end_array();
        w.key("additionalProperties").boolean(false).end_object().end_object().end_object();
    }
    w.end_array();
}

// A chat request of about `size` bytes as a coding agent sends it after a long session: a system prompt, then
// rounds of the model calling a tool and the tool answering with a file.
Request agent_request(size_t size) {
    test::Random random(42);
    Request request;
    request.body.resize(size + (4 << 20));
    Writer w(request.body.data(), request.body.size());
    const auto message = [&](std::string_view role, std::string content) {
        w.begin_object().key("role").string(role).key("content").string(content);
        request.contents.push_back(std::move(content));
    };
    w.begin_object().key("model").string("qwen4-35b-a3b").key("stream").boolean(true);
    w.key("temperature").number(0.7).key("max_tokens").integer(8192);
    w.key("messages").begin_array();
    message("system", prose(random, 60));
    w.end_object();
    message("user", prose(random, 12) + "```cpp\n" + source_file(random, 40) + "```\n");
    w.end_object();
    while (w.size() < size) {
        // the model explains and calls a tool; every third call writes a file, its text escaped a second time
        message("assistant", prose(random, 2 + random.below(8)));
        char arguments[1 << 17];
        Writer call(arguments, sizeof arguments);
        call.begin_object().key("path").string("src/" + std::string(kWords[random.below(std::size(kWords))]) + ".cpp");
        if (random.below(3) == 0) call.key("content").string(source_file(random, 20 + random.below(150)));
        call.end_object();
        w.key("tool_calls").begin_array().begin_object().key("id").string("call_" + std::to_string(request.tool_calls));
        w.key("type").string("function").key("function").begin_object().key("name").string("write_file");
        w.key("arguments").string(call.view()).end_object().end_object().end_array().end_object();
        ++request.tool_calls;
        // the tool answers with a file
        message("tool", source_file(random, 150 + random.below(700)));
        w.key("tool_call_id").string("call_" + std::to_string(request.tool_calls - 1)).end_object();
    }
    w.end_array();
    write_tools(w, random, 24);
    w.end_object();
    CHECK(w.ok());
    request.body.resize(w.size());
    return request;
}

// ---- output -------------------------------------------------------------------------------------------------

volatile size_t sink;   // keeps results alive

void row(const char* what, const char* format, double value, const char* note = "") {
    char number[64];
    std::snprintf(number, sizeof number, format, value);
    std::printf("  %-66s %12s  %s\n", what, number, note);
}

double megabytes(size_t bytes) { return static_cast<double>(bytes) / 1e6; }
double rate(size_t bytes, double seconds) { return static_cast<double>(bytes) / 1e9 / seconds; }   // GB/s

}  // namespace

bool test_speed() {
    std::printf("speed: the fastest of several runs, one thread, GB = 10^9 bytes\n");
    const unsigned fast_cores = test::use_cores(true);
    if (fast_cores != 0) std::printf("  on one of the %u performance cores unless a line says otherwise\n", fast_cores);
    else std::printf("  on whichever core the scheduler picks\n");
    bool fast_enough = true;
    char label[160];
    Document document;

    // ---- reading ----
    const Request request = agent_request(20 << 20);
    const std::string_view body = request.body;
    CHECK(document.parse(body));
    {   // it is the request we think it is: every message comes back as it went in
        const Value& messages = document.root()["messages"];
        CHECK(messages.size() == request.contents.size());
        bool equal = messages.size() == request.contents.size();
        for (size_t i = 0; equal && i < messages.size(); ++i) equal = messages[i]["content"].as_string() == request.contents[i];
        CHECK(equal);
        CHECK(document.root()["tools"].size() == 24 && document.root()["max_tokens"].as_int64() == 8192);
    }
    size_t escapes = 0, beyond_ascii = 0;
    for (const char c : body) {
        escapes += c == '\\';
        beyond_ascii += static_cast<unsigned char>(c) >= 0x80;
    }
    std::printf("  the request: %.1f MB, %zu messages, %zu tool calls, a backslash every %.0f bytes, %.1f %% of the bytes not ASCII\n",
                megabytes(body.size()), request.contents.size(), request.tool_calls,
                static_cast<double>(body.size()) / static_cast<double>(escapes),
                100.0 * static_cast<double>(beyond_ascii) / static_cast<double>(body.size()));

    double seconds = test::fastest(15, [&] {
        document.parse(body);
        sink = document.root().size();
    });
    const double read_rate = rate(body.size(), seconds);
    std::snprintf(label, sizeof label, "read the %.1f MB request, arena reused (%.1f ms)", megabytes(body.size()), seconds * 1e3);
    row(label, "%.2f GB/s", read_rate, read_rate >= 1.0 ? "required: 1 GB/s" : "TOO SLOW, required: 1 GB/s");
    fast_enough = fast_enough && read_rate >= 1.0;

    seconds = test::fastest(5, [&] {
        Document fresh;
        fresh.parse(body);
        sink = fresh.root().size();
    });
    std::snprintf(label, sizeof label, "  the same with a new document each time (%.0f MB arena, %.1f ms)", megabytes(document.capacity()), seconds * 1e3);
    row(label, "%.2f GB/s", rate(body.size(), seconds));

    {   // a request that carries an image: one string of 20 MB without anything to unescape
        std::string image = "{\"image_url\":{\"url\":\"data:image/png;base64,";
        test::Random random(7);
        while (image.size() < (20u << 20)) image += "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"[random.below(64)];
        image += "\"}}";
        CHECK(document.parse(image));
        seconds = test::fastest(9, [&] {
            document.parse(image);
            sink = document.root().size();
        });
        row("read 20 MB that are one base64 string (a view, nothing copied)", "%.2f GB/s", rate(image.size(), seconds));
    }
    {   // text that is mostly not ASCII
        std::string text = "[\"";
        test::Random random(8);
        while (text.size() < (20u << 20)) {
            static constexpr std::string_view pieces[] = {"计算总和，返回结果。", "größer als die Länge – ", "исходный код ", "données reçues ", "🚀 ", "the buffer\\n"};
            text += pieces[random.below(std::size(pieces))];
        }
        text += "\"]";
        CHECK(document.parse(text));
        seconds = test::fastest(9, [&] {
            document.parse(text);
            sink = document.root().size();
        });
        row("read 20 MB of Chinese, German, Russian and French text", "%.2f GB/s", rate(text.size(), seconds));
    }
    {   // many small values instead of few long strings, compact and indented
        std::string records;
        records.resize(8 << 20);
        Writer w(records.data(), records.size());
        test::Random random(9);
        w.begin_array();
        for (int i = 0; i < 40000; ++i) {
            w.begin_object().key("id").integer(static_cast<int64_t>(random.below(1000000))).key("name").string("item-" + std::to_string(i));
            w.key("price").number(static_cast<double>(random.below(100000)) / 100).key("tags").begin_array().string("a").string("bc").string("def").end_array();
            w.key("active").boolean(i % 3 != 0).key("size").begin_object().key("w").number(1.5).key("h").number(2.25).key("d").number(0.125).end_object();
            w.key("note").null().end_object();
        }
        w.end_array();
        CHECK(w.ok());
        records.resize(w.size());
        CHECK(document.parse(records, {.max_nodes = 1u << 24}));
        size_t nodes = 1;
        for (const Value& record : document.root().items()) nodes += 1 + 2 * record.size() + record["tags"].size() + 2 * record["size"].size();
        seconds = test::fastest(9, [&] {
            document.parse(records, {.max_nodes = 1u << 24});
            sink = document.root().size();
        });
        std::snprintf(label, sizeof label, "read %.1f MB of small records (%.1f ns per value)", megabytes(records.size()), seconds * 1e9 / static_cast<double>(nodes));
        row(label, "%.2f GB/s", rate(records.size(), seconds));
        std::string indented;
        CHECK(dump(document.root(), indented, {.indent = "  "}) == Errc::ok);
        seconds = test::fastest(9, [&] {
            document.parse(indented, {.max_nodes = 1u << 24});
            sink = document.root().size();
        });
        std::snprintf(label, sizeof label, "  the same indented by two spaces (%.1f MB, %.1f ns per value)", megabytes(indented.size()), seconds * 1e9 / static_cast<double>(nodes));
        row(label, "%.2f GB/s", rate(indented.size(), seconds));
    }
    {   // one small request, as most requests of a chat are not
        const std::string_view small =
            R"({"model":"qwen4-35b-a3b-q6-dflash2","messages":[{"role":"system","content":"You are a helpful assistant."},)"
            R"({"role":"user","content":"Write a haiku about parsing JSON.\nKeep it short."}],"temperature":0.7,"top_p":0.9,)"
            R"("max_tokens":256,"stream":true,"stream_options":{"include_usage":true},"stop":["</s>","\n\n"]})";
        CHECK(document.parse(small));
        const int rounds = 200000;
        seconds = test::fastest(7, [&] {
            for (int i = 0; i < rounds; ++i) document.parse(small);
            sink = document.root().size();
        });
        std::snprintf(label, sizeof label, "read a request of %zu bytes, arena reused", small.size());
        row(label, "%.0f ns", seconds * 1e9 / rounds);
        seconds = test::fastest(7, [&] {
            for (int i = 0; i < rounds; ++i) {
                Document fresh;
                fresh.parse(small);
                sink = fresh.root().size();
            }
        });
        row("  the same with a new document each time", "%.0f ns", seconds * 1e9 / rounds);
    }
    {   // numbers: few digits take the exact fast path, many go through the standard library
        std::string few = "[", many = "[";
        test::Random random(10);
        const int count = 100000;
        for (int i = 0; i < count; ++i) {
            few += std::to_string(random.below(100000)) + "." + std::to_string(random.below(1000)) + ",";
            many += "-65." + std::to_string(100000000000000 + random.below(900000000000000)) + ",";
        }
        few.back() = ']';
        many.back() = ']';
        CHECK(document.parse(few) && document.parse(many));
        seconds = test::fastest(9, [&] { document.parse(few); });
        row("read a double with up to 8 digits (exact fast path)", "%.1f ns", seconds * 1e9 / count);
        seconds = test::fastest(9, [&] { document.parse(many); });
        row("read a double with 17 digits (std::from_chars)", "%.1f ns", seconds * 1e9 / count);
    }

    // ---- escaping ----
    std::string everything;
    for (const std::string& content : request.contents) everything += content;
    const std::unique_ptr<char[]> escaped(new char[escape_bound(everything.size())]);
    seconds = test::fastest(9, [&] { sink = static_cast<size_t>(escape(escaped.get(), everything) - escaped.get()); });
    const double escape_rate = rate(everything.size(), seconds);
    std::snprintf(label, sizeof label, "escape the %.1f MB of message text (source code and prose)", megabytes(everything.size()));
    row(label, "%.2f GB/s", escape_rate, escape_rate >= 1.0 ? "required: 1 GB/s" : "TOO SLOW, required: 1 GB/s");
    fast_enough = fast_enough && escape_rate >= 1.0;
    seconds = test::fastest(9, [&] { sink = static_cast<size_t>(escape_ascii(escaped.get(), everything) - escaped.get()); });
    row("  the same as ASCII (ensure_ascii)", "%.2f GB/s", rate(everything.size(), seconds));
    {
        const std::string plain(16 << 20, 'x');
        seconds = test::fastest(9, [&] { sink = static_cast<size_t>(escape(escaped.get(), plain) - escaped.get()); });
        row("escape 16 MB with nothing to escape", "%.2f GB/s", rate(plain.size(), seconds));
        std::string dense;
        while (dense.size() < (4u << 20)) dense += "{\\\"path\\\": \\\"C:\\\\\\\\src\\\\\\\\a.cpp\\\", \\\"n\\\": 1}\\n";
        const std::unique_ptr<char[]> room(new char[escape_bound(dense.size())]);
        seconds = test::fastest(9, [&] { sink = static_cast<size_t>(escape(room.get(), dense) - room.get()); });
        row("escape 4 MB of JSON that was escaped once already (every 3rd byte)", "%.2f GB/s", rate(dense.size(), seconds));
    }

    // ---- one streaming event per generated token ----
    static constexpr std::string_view pieces[] = {" the", " return", "\n", "    ", " \"", "std", "::", "printf", "(\"", " gr\xC3\xB6\xC3\x9F" "er",
                                                  " value", ";", "\n\n", " // ", " buffer", "[i]"};
    char event[512];
    Writer w(event, sizeof event);
    const int events = 2000000;
    size_t bytes = 0;
    seconds = test::fastest(7, [&] {
        size_t total = 0;
        for (int i = 0; i < events; ++i) {
            w.reset();
            w.begin_object();
            w.key("id").string("chatcmpl-9f8e7d6c5b4a3f2e");
            w.key("object").string("chat.completion.chunk");
            w.key("created").integer(1765142400 + (i >> 16));
            w.key("model").string("qwen4-35b-a3b-q6-dflash2");
            w.key("choices").begin_array().begin_object();
            w.key("index").integer(0);
            w.key("delta").begin_object().key("content").string(pieces[i & 15]).end_object();
            w.key("finish_reason").null();
            w.end_object().end_array();
            w.end_object();
            total += w.size();
        }
        bytes = total;
        sink = total;
    });
    CHECK(w.ok() && document.parse(w.view()) && document.root()["choices"][0]["delta"]["content"].as_string() == pieces[(events - 1) & 15]);
    const double event_ns = seconds * 1e9 / events;
    std::snprintf(label, sizeof label, "write one streaming event, field by field (%zu bytes)", bytes / events);
    row(label, "%.0f ns", event_ns, event_ns <= 300 ? "required: well under 1000 ns" : "TOO SLOW, required: well under 1000 ns");
    fast_enough = fast_enough && event_ns <= 300;
    {
        const std::string_view head = R"({"id":"chatcmpl-9f8e7d6c5b4a3f2e","object":"chat.completion.chunk","created":1765142400,)"
                                      R"("model":"qwen4-35b-a3b-q6-dflash2","choices":[{"index":0,"delta":{"content":)";
        const std::string_view tail = R"(},"finish_reason":null}]})";
        seconds = test::fastest(7, [&] {
            size_t total = 0;
            for (int i = 0; i < events; ++i) {
                w.reset();
                w.append(head).string(pieces[i & 15]).append(tail);
                total += w.size();
            }
            sink = total;
        });
        CHECK(w.ok() && document.parse(w.view()) && document.root()["model"].as_string() == "qwen4-35b-a3b-q6-dflash2");
        row("  the same from a prepared head and tail around the escaped text", "%.0f ns", seconds * 1e9 / events);
    }

    // ---- numbers ----
    {
        test::Random random(11);
        std::vector<uint64_t> integers(4096);
        std::vector<double> doubles(4096);
        for (size_t i = 0; i < integers.size(); ++i) {
            integers[i] = random.next() >> (random.below(4) * 16 + random.below(16));   // 1 to 20 digits
            doubles[i] = static_cast<double>(random.below(2000000)) / 1000 - 1000;      // like -0.25 or 512.125
        }
        char text[64];
        const int rounds = 500;
        seconds = test::fastest(7, [&] {
            size_t total = 0;
            for (int r = 0; r < rounds; ++r) {
                for (const uint64_t value : integers) total += static_cast<size_t>(write_uint(text, value) - text);
            }
            sink = total;
        });
        const double ours = seconds * 1e9 / (rounds * static_cast<double>(integers.size()));
        seconds = test::fastest(7, [&] {
            size_t total = 0;
            for (int r = 0; r < rounds; ++r) {
                for (const uint64_t value : integers) total += static_cast<size_t>(std::to_chars(text, text + sizeof text, value).ptr - text);
            }
            sink = total;
        });
        std::snprintf(label, sizeof label, "write an integer of 1 to 20 digits (std::to_chars: %.1f ns)", seconds * 1e9 / (rounds * static_cast<double>(integers.size())));
        row(label, "%.1f ns", ours);
        seconds = test::fastest(7, [&] {
            size_t total = 0;
            for (int r = 0; r < rounds / 10; ++r) {
                for (const double value : doubles) total += static_cast<size_t>(write_double(text, value) - text);
            }
            sink = total;
        });
        const double repr = seconds * 1e9 / (rounds / 10 * static_cast<double>(doubles.size()));
        seconds = test::fastest(7, [&] {
            size_t total = 0;
            for (int r = 0; r < rounds / 10; ++r) {
                for (const double value : doubles) total += static_cast<size_t>(std::to_chars(text, text + sizeof text, value, std::chars_format::scientific).ptr - text);
            }
            sink = total;
        });
        std::snprintf(label, sizeof label, "write a double as Python's repr (of that std::to_chars: %.1f ns)", seconds * 1e9 / (rounds / 10 * static_cast<double>(doubles.size())));
        row(label, "%.1f ns", repr);
    }

    // ---- printing trees ----
    {
        CHECK(document.parse(body));
        const Value& tools = document.root()["tools"];
        std::string out;
        CHECK(dump(tools, out, {.ensure_ascii = false}) == Errc::ok);
        const size_t size = out.size();
        const int rounds = 2000;
        seconds = test::fastest(7, [&] {
            for (int i = 0; i < rounds; ++i) {
                out.clear();
                dump(tools, out, {.ensure_ascii = false});
            }
            sink = out.size();
        });
        std::snprintf(label, sizeof label, "print 24 tool definitions as json.dumps does (%.1f KB, %.1f us)", static_cast<double>(size) / 1e3, seconds * 1e6 / rounds);
        row(label, "%.2f GB/s", rate(size * rounds, seconds));
        out.clear();
        CHECK(dump(document.root(), out, {.ensure_ascii = false}) == Errc::ok);
        seconds = test::fastest(5, [&] {
            out.clear();
            dump(document.root(), out, {.ensure_ascii = false});
            sink = out.size();
        });
        std::snprintf(label, sizeof label, "print the whole %.1f MB request", megabytes(out.size()));
        row(label, "%.2f GB/s", rate(out.size(), seconds));
        const size_t utf8_size = out.size();
        seconds = test::fastest(5, [&] {
            out.clear();
            dump(document.root(), out);
            sink = out.size();
        });
        row("  the same with ensure_ascii", "%.2f GB/s", rate(utf8_size, seconds));
    }
    return fast_enough;
}
