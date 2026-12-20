// util.h - small helpers of the server: wall-clock and monotonic time, random hex ids, and a JSON builder that writes
// Python's json.dumps spacing (", " and ": ", UTF-8 kept), the form Basalt's answers have, into a std::string.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "src/json/json.h"
#include "src/json/writer.h"

namespace fp4::server {

// The parts of a JSON tree made by hand (json::Value references what it holds): they live here as long as the
// tree is used.
struct JsonStore {
    std::vector<std::unique_ptr<json::Value[]>> arrays;
    std::vector<std::unique_ptr<json::Member[]>> objects;
    std::vector<std::unique_ptr<std::string>> strings;
};

// Seconds since 1970 with sub-millisecond fractions (GetSystemTimePreciseAsFileTime).
double unix_now() noexcept;
// Monotonic milliseconds (QueryPerformanceCounter).
double mono_ms() noexcept;

// `digits` lowercase hex digits from BCryptGenRandom.
std::string random_hex(int digits);
// `n` characters of [a-zA-Z0-9] from BCryptGenRandom, evenly drawn: Mistral's tool call ids (9 of them; vLLM makes
// them so and Mistral clients check "alphanumeric, length 9").
std::string random_alnum(int n);
uint64_t random_u64() noexcept;

// Python's round(x, n) for the numbers of timings (n decimals, halves away from zero is close enough here).
double round_to(double x, int decimals) noexcept;

// Appends the inside of a JSON string (no quotes), UTF-8 kept: json.dumps(..., ensure_ascii=False).
void append_escaped(std::string& out, std::string_view text);

// Builds JSON with Python's default separators. Keys and values in order; the builder places ", " between them.
class JsonOut {
public:
    explicit JsonOut(std::string& out) : s_(out) {}

    JsonOut& obj() { sep(); s_ += '{'; push(); return *this; }
    JsonOut& end_obj() { pop(); s_ += '}'; return *this; }
    JsonOut& arr() { sep(); s_ += '['; push(); return *this; }
    JsonOut& end_arr() { pop(); s_ += ']'; return *this; }
    JsonOut& key(std::string_view k) {
        sep();
        s_ += '"';
        append_escaped(s_, k);
        s_ += "\": ";
        after_key_ = true;
        return *this;
    }
    JsonOut& str(std::string_view v) {
        sep();
        s_ += '"';
        append_escaped(s_, v);
        s_ += '"';
        return *this;
    }
    JsonOut& integer(int64_t v) {
        sep();
        char b[json::kNumberRoom];
        s_.append(b, static_cast<size_t>(json::write_int(b, v) - b));
        return *this;
    }
    // A finite double as Python's repr; NaN and infinities become null (Python would refuse them).
    JsonOut& number(double v);
    JsonOut& boolean(bool v) { sep(); s_ += v ? "true" : "false"; return *this; }
    JsonOut& null() { sep(); s_ += "null"; return *this; }
    // A value that is JSON text already.
    JsonOut& raw(std::string_view json) { sep(); s_ += json; return *this; }
    // A parsed value printed as json.dumps(ensure_ascii=False) prints it.
    JsonOut& value(const json::Value& v);

    // Shorthands for "key": value.
    JsonOut& kv(std::string_view k, std::string_view v) { return key(k).str(v); }
    JsonOut& kv_int(std::string_view k, int64_t v) { return key(k).integer(v); }
    JsonOut& kv_num(std::string_view k, double v) { return key(k).number(v); }
    JsonOut& kv_bool(std::string_view k, bool v) { return key(k).boolean(v); }
    JsonOut& kv_null(std::string_view k) { return key(k).null(); }

private:
    void sep() {
        if (after_key_) {
            after_key_ = false;
            return;
        }
        if (depth_ > 0 && !first_[depth_]) s_ += ", ";
        if (depth_ > 0) first_[depth_] = false;
    }
    void push() {
        if (depth_ + 1 < kDepth) ++depth_;
        first_[depth_] = true;
    }
    void pop() {
        if (depth_ > 0) --depth_;
    }

    static constexpr int kDepth = 32;
    std::string& s_;
    bool first_[kDepth] = {};
    int depth_ = 0;
    bool after_key_ = false;
};

// The body of an error answer: {"error": {"type": ..., "message": ...}} (+ "param", "code" when given).
std::string error_body(std::string_view type, std::string_view message, std::string_view code = {},
                       std::string_view param = {}, bool with_param = false);

// Python's bool() of a JSON value (what "if req.get(key):" means).
bool truthy_json(const json::Value& v) noexcept;

// Cuts `text` to at most `max_chars` code points (S14 2.12: the monitor keeps 131,072 characters). True if cut.
bool cut_chars(std::string& text, size_t max_chars);

}  // namespace fp4::server
