// writer.h - writing JSON text into a buffer the caller owns: no allocation, no exceptions, one pass.
// The server builds one streaming event per generated token with it, so the string escaper works sixteen bytes
// at a time and the small calls are inline. dump() in json.h prints trees with the same escapers and numbers.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

namespace fp4::json {

// The most bytes escape() and escape_ascii() touch for n bytes of text: every byte can become \u00XX, and
// their block stores reach up to 15 bytes past the text they keep.
constexpr size_t escape_bound(size_t n) noexcept { return n * 6 + 16; }

// Writes the inside of a JSON string for `text` (no quotes) and returns the new end. dst needs
// escape_bound(text.size()) bytes. Bytes from 0x80 up are copied as they are: pass valid UTF-8.
char* escape(char* dst, std::string_view text) noexcept;

// The same with everything outside printable ASCII as \uXXXX, exactly as Python's ensure_ascii=True.
// Bytes that are not valid UTF-8 become �.
char* escape_ascii(char* dst, std::string_view text) noexcept;

// Room the three number writers need at dst whatever the value is: they store in fixed-size steps.
inline constexpr size_t kNumberRoom = 24;

// Decimal digits of an integer. Returns the new end.
char* write_uint(char* dst, uint64_t value) noexcept;
char* write_int(char* dst, int64_t value) noexcept;

// A finite double as Python's repr prints it: the shortest digits that read back as the same double, 1e+16 style
// exponents below 1e-4 and from 1e16, otherwise a decimal point and at least one digit after it.
char* write_double(char* dst, double value) noexcept;

// Appends compact JSON to [buffer, buffer + capacity). The writer places the commas; the caller keeps
// begin/end calls balanced and writes a key before each value inside an object. Output that does not fit is
// never written past the buffer: ok() turns false, exactly when the text needs more than `capacity` bytes, and
// stays false.
class Writer {
public:
    Writer(char* buffer, size_t capacity) noexcept
        : begin_(buffer), cur_(buffer), end_(buffer + capacity), capacity_(capacity) {}

    Writer& begin_object() noexcept { return open('{'); }
    Writer& end_object() noexcept { return close('}'); }
    Writer& begin_array() noexcept { return open('['); }
    Writer& end_array() noexcept { return close(']'); }

    // "name": - escaped like any string.
    Writer& key(std::string_view name) noexcept {
        string(name);
        if (room(1)) *cur_++ = ':';
        comma_ = false;
        return *this;
    }

    Writer& string(std::string_view text) noexcept {
        if (static_cast<size_t>(end_ - cur_) >= escape_bound(text.size()) + 3) [[likely]] {
            if (comma_) *cur_++ = ',';
            *cur_++ = '"';
            cur_ = escape(cur_, text);
            *cur_++ = '"';
            comma_ = true;
            return *this;
        }
        return string_tight(text);
    }

    Writer& integer(int64_t value) noexcept {
        if (static_cast<size_t>(end_ - cur_) > kNumberRoom) [[likely]] {
            if (comma_) *cur_++ = ',';
            cur_ = write_int(cur_, value);
            comma_ = true;
            return *this;
        }
        char text[kNumberRoom];
        return raw({text, static_cast<size_t>(write_int(text, value) - text)});
    }

    Writer& unsigned_integer(uint64_t value) noexcept {
        if (static_cast<size_t>(end_ - cur_) > kNumberRoom) [[likely]] {
            if (comma_) *cur_++ = ',';
            cur_ = write_uint(cur_, value);
            comma_ = true;
            return *this;
        }
        char text[kNumberRoom];
        return raw({text, static_cast<size_t>(write_uint(text, value) - text)});
    }

    // JSON has no text for infinities and NaN: they make the writer fail.
    Writer& number(double value) noexcept;

    Writer& boolean(bool value) noexcept { return value ? raw("true") : raw("false"); }
    Writer& null() noexcept { return raw("null"); }

    // A value that already is JSON text.
    Writer& raw(std::string_view json) noexcept {
        if (room(json.size() + static_cast<size_t>(comma_))) {
            if (comma_) *cur_++ = ',';
            std::memcpy(cur_, json.data(), json.size());
            cur_ += json.size();
            comma_ = true;
        }
        return *this;
    }

    // Bytes as they are, outside the comma bookkeeping: nothing is put before them and the next value or key
    // follows them directly. For a prepared fragment such as {"choices":[{"delta":{"content": and its tail.
    Writer& append(std::string_view text) noexcept {
        if (room(text.size())) {
            std::memcpy(cur_, text.data(), text.size());
            cur_ += text.size();
            comma_ = false;
        }
        return *this;
    }

    bool ok() const noexcept { return ok_; }
    size_t size() const noexcept { return static_cast<size_t>(cur_ - begin_); }
    const char* data() const noexcept { return begin_; }
    std::string_view view() const noexcept { return {begin_, size()}; }

    // Back to an empty buffer, for the next event.
    void reset() noexcept {
        cur_ = begin_;
        end_ = begin_ + capacity_;
        comma_ = false;
        ok_ = true;
    }

private:
    // After a failure end_ equals cur_, so every later request for room fails as well.
    bool room(size_t n) noexcept {
        if (static_cast<size_t>(end_ - cur_) >= n) [[likely]] return true;
        end_ = cur_;
        ok_ = false;
        return false;
    }

    Writer& open(char bracket) noexcept {
        if (room(1 + static_cast<size_t>(comma_))) {
            if (comma_) *cur_++ = ',';
            *cur_++ = bracket;
            comma_ = false;
        }
        return *this;
    }

    Writer& close(char bracket) noexcept {
        if (room(1)) {
            *cur_++ = bracket;
            comma_ = true;
        }
        return *this;
    }

    // The string does not fit together with its worst-case escapes: counts every byte.
    Writer& string_tight(std::string_view text) noexcept;

    char* begin_;
    char* cur_;
    char* end_;
    size_t capacity_;
    bool comma_ = false;   // a comma is due before the next value or key
    bool ok_ = true;
};

}  // namespace fp4::json
