// A small JSON reader for the tests: reads the Basalt golden files (tests/golden/basalt/tokenize*.json) into a tree.
// Test code only; the server uses the JSON component.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace fp4::text::test {

struct Json {
    enum Type { kNull, kBool, kNumber, kString, kArray, kObject } type = kNull;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;

    const Json* get(std::string_view key) const {
        for (const auto& [k, v] : obj)
            if (k == key) return &v;
        return nullptr;
    }
};

class JsonParser {
public:
    explicit JsonParser(std::string_view s) : p_(s.data()), end_(s.data() + s.size()) {}
    bool parse(Json& out) {
        if (!value(out, 0)) return false;
        ws();
        return p_ == end_;
    }

private:
    void ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\n' || *p_ == '\r' || *p_ == '\t')) ++p_;
    }
    bool lit(const char* w) {
        const std::size_t n = std::strlen(w);
        if (static_cast<std::size_t>(end_ - p_) < n || std::memcmp(p_, w, n) != 0) return false;
        p_ += n;
        return true;
    }
    static void put(std::uint32_t cp, std::string& o) {
        if (cp < 0x80) o += static_cast<char>(cp);
        else if (cp < 0x800) o += static_cast<char>(0xC0 | cp >> 6), o += static_cast<char>(0x80 | (cp & 63));
        else if (cp < 0x10000)
            o += static_cast<char>(0xE0 | cp >> 12), o += static_cast<char>(0x80 | ((cp >> 6) & 63)),
                o += static_cast<char>(0x80 | (cp & 63));
        else
            o += static_cast<char>(0xF0 | cp >> 18), o += static_cast<char>(0x80 | ((cp >> 12) & 63)),
                o += static_cast<char>(0x80 | ((cp >> 6) & 63)), o += static_cast<char>(0x80 | (cp & 63));
    }
    bool hex4(std::uint32_t& v) {
        if (end_ - p_ < 4) return false;
        v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = *p_++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= c - '0';
            else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
            else return false;
        }
        return true;
    }
    bool string(std::string& o) {
        if (p_ >= end_ || *p_ != '"') return false;
        ++p_;
        while (p_ < end_) {
            const char c = *p_++;
            if (c == '"') return true;
            if (c != '\\') {
                o += c;
                continue;
            }
            if (p_ >= end_) return false;
            const char e = *p_++;
            switch (e) {
                case 'n': o += '\n'; break;
                case 't': o += '\t'; break;
                case 'r': o += '\r'; break;
                case 'b': o += '\b'; break;
                case 'f': o += '\f'; break;
                case 'u': {
                    std::uint32_t cp;
                    if (!hex4(cp)) return false;
                    if (cp >= 0xD800 && cp < 0xDC00 && end_ - p_ >= 6 && p_[0] == '\\' && p_[1] == 'u') {
                        const char* save = p_;
                        p_ += 2;
                        std::uint32_t lo;
                        if (hex4(lo) && lo >= 0xDC00 && lo < 0xE000) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        else p_ = save;
                    }
                    put(cp, o);  // a lone surrogate would come out as CESU bytes; the golden files have none
                    break;
                }
                default: o += e;
            }
        }
        return false;
    }
    bool value(Json& v, int depth) {
        if (depth > 100) return false;
        ws();
        if (p_ >= end_) return false;
        switch (*p_) {
            case '{':
                ++p_;
                v.type = Json::kObject;
                ws();
                if (p_ < end_ && *p_ == '}') return ++p_, true;
                for (;;) {
                    ws();
                    std::string k;
                    if (!string(k)) return false;
                    ws();
                    if (p_ >= end_ || *p_++ != ':') return false;
                    v.obj.emplace_back(std::move(k), Json{});
                    if (!value(v.obj.back().second, depth + 1)) return false;
                    ws();
                    if (p_ < end_ && *p_ == ',') { ++p_; continue; }
                    if (p_ < end_ && *p_ == '}') return ++p_, true;
                    return false;
                }
            case '[':
                ++p_;
                v.type = Json::kArray;
                ws();
                if (p_ < end_ && *p_ == ']') return ++p_, true;
                for (;;) {
                    v.arr.emplace_back();
                    if (!value(v.arr.back(), depth + 1)) return false;
                    ws();
                    if (p_ < end_ && *p_ == ',') { ++p_; continue; }
                    if (p_ < end_ && *p_ == ']') return ++p_, true;
                    return false;
                }
            case '"': v.type = Json::kString; return string(v.str);
            case 't': v.type = Json::kBool; v.b = true; return lit("true");
            case 'f': v.type = Json::kBool; return lit("false");
            case 'n': return lit("null");
            default: {
                char* e = nullptr;
                v.type = Json::kNumber;
                v.num = std::strtod(p_, &e);
                if (e == p_) return false;
                p_ = e;
                return true;
            }
        }
    }

    const char* p_;
    const char* end_;
};

}  // namespace fp4::text::test
