// util.cpp - time, random ids and the Python-spaced JSON builder of util.h.
#include "src/server/util.h"

#ifdef _WIN32
#include <windows.h>
#include <bcrypt.h>
#else
#include <ctime>

#include "src/sys/linux.h"
#endif

#include <cmath>

namespace fp4::server {

#ifdef _WIN32
double unix_now() noexcept {
    FILETIME ft;
    GetSystemTimePreciseAsFileTime(&ft);
    const uint64_t t = (uint64_t{ft.dwHighDateTime} << 32) | ft.dwLowDateTime;   // 100 ns since 1601
    return static_cast<double>(t - 116444736000000000ull) * 1e-7;
}

double mono_ms() noexcept {
    static const double inv = [] {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        return 1000.0 / static_cast<double>(f.QuadPart);
    }();
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return static_cast<double>(c.QuadPart) * inv;
}

uint64_t random_u64() noexcept {
    uint64_t v = 0;
    if (BCryptGenRandom(nullptr, reinterpret_cast<PUCHAR>(&v), sizeof v, BCRYPT_USE_SYSTEM_PREFERRED_RNG) != 0) {
        LARGE_INTEGER c;   // never expected; a clock is still a different seed every time
        QueryPerformanceCounter(&c);
        v = static_cast<uint64_t>(c.QuadPart) * 0x9E3779B97F4A7C15ull;
    }
    return v;
}
#else
double unix_now() noexcept {
    timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

double mono_ms() noexcept { return static_cast<double>(sys::monotonic_ns()) * 1e-6; }

uint64_t random_u64() noexcept {
    uint64_t v = 0;
    // never expected to fail; a clock is still a different seed every time
    if (!sys::random_bytes(&v, sizeof v)) v = sys::monotonic_ns() * 0x9E3779B97F4A7C15ull;
    return v;
}
#endif

std::string random_hex(int digits) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s;
    s.reserve(static_cast<size_t>(digits));
    while (static_cast<int>(s.size()) < digits) {
        uint64_t v = random_u64();
        for (int i = 0; i < 16 && static_cast<int>(s.size()) < digits; ++i, v >>= 4) s += kHex[v & 15];
    }
    return s;
}

std::string random_alnum(int n) {
    static constexpr char kChars[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    std::string s;
    s.reserve(static_cast<size_t>(n));
    while (static_cast<int>(s.size()) < n) {
        uint64_t v = random_u64();
        for (int i = 0; i < 8 && static_cast<int>(s.size()) < n; ++i, v >>= 8)
            if ((v & 255) < 248) s += kChars[(v & 255) % 62];   // 248 = 4 x 62: no character drawn more often
    }
    return s;
}

double round_to(double x, int decimals) noexcept {
    static constexpr double kScale[] = {1, 10, 100, 1000, 1e4, 1e5, 1e6, 1e7, 1e8};
    const double s = kScale[decimals < 0 ? 0 : (decimals > 8 ? 8 : decimals)];
    return std::round(x * s) / s;
}

void append_escaped(std::string& out, std::string_view text) {
    const size_t at = out.size();
    out.resize(at + json::escape_bound(text.size()));
    char* end = json::escape(out.data() + at, text);
    out.resize(static_cast<size_t>(end - out.data()));
}

JsonOut& JsonOut::number(double v) {
    if (!std::isfinite(v)) return null();
    sep();
    char b[json::kNumberRoom];
    s_.append(b, static_cast<size_t>(json::write_double(b, v) - b));
    return *this;
}

JsonOut& JsonOut::value(const json::Value& v) {
    std::string text;
    if (json::dump(v, text, {.ensure_ascii = false}) != json::Errc::ok) return null();
    return raw(text);
}

std::string error_body(std::string_view type, std::string_view message, std::string_view code, std::string_view param,
                       bool with_param) {
    std::string s;
    JsonOut j(s);
    j.obj().key("error").obj();
    if (!type.empty()) j.kv("type", type);
    if (with_param) {
        if (param.empty())
            j.kv_null("param");
        else
            j.kv("param", param);
    }
    if (!code.empty()) j.kv("code", code);
    j.kv("message", message).end_obj().end_obj();
    return s;
}

bool cut_chars(std::string& text, size_t max_chars) {
    if (text.size() <= max_chars) return false;   // bytes >= code points
    size_t chars = 0;
    for (size_t i = 0; i < text.size(); ++i) {
        if ((static_cast<unsigned char>(text[i]) & 0xC0) != 0x80) {
            if (chars == max_chars) {
                text.resize(i);
                return true;
            }
            ++chars;
        }
    }
    return false;
}

}  // namespace fp4::server

namespace fp4::server {

bool truthy_json(const json::Value& v) noexcept {
    switch (v.type()) {
        case json::Type::null: return false;
        case json::Type::boolean: return v.as_bool();
        case json::Type::number: return v.as_double() != 0.0 || !v.integer_text().empty();
        case json::Type::string: return !v.as_string().empty();
        default: return v.size() > 0;
    }
}

}  // namespace fp4::server
