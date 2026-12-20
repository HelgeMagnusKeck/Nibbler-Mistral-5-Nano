// json.cpp - the small parts of the tree: lookups, error texts, positions and the document's memory.
// The reader is in parse.cpp, the printer in dump.cpp.
#include "src/json/json.h"

#include <charconv>
#include <cstdlib>
#include <utility>

namespace fp4::json {

namespace {
constexpr Value kNull;
}

double Value::as_double() const noexcept {
    if (kind_ == Kind::real) return u_.d;
    if (kind_ == Kind::int64) return static_cast<double>(u_.i);
    if (kind_ != Kind::big_integer) return 0.0;
    // Rare: an integer beyond int64. The reader has checked that it rounds to a finite double.
    double d = 0.0;
    std::from_chars(u_.s, u_.s + size_, d);
    return d;
}

const Value* Value::find(std::string_view key) const noexcept {
    for (const Member& member : members()) {
        if (member.key == key) return &member.value;
    }
    return nullptr;
}

const Value& Value::operator[](std::string_view key) const noexcept {
    const Value* found = find(key);
    return found != nullptr ? *found : kNull;
}

const Value& Value::operator[](size_t index) const noexcept {
    return kind_ == Kind::array && index < size_ ? u_.a[index] : kNull;
}

const char* message(Errc code) noexcept {
    switch (code) {
    case Errc::ok: return "no error";
    case Errc::input_too_large: return "the text is larger than 4 GiB";
    case Errc::out_of_memory: return "out of memory";
    case Errc::unexpected_end: return "the text ends inside a value";
    case Errc::expected_value: return "a value was expected";
    case Errc::expected_key: return "an object key in double quotes was expected";
    case Errc::expected_colon: return "':' was expected after the object key";
    case Errc::expected_comma_or_bracket: return "',' or ']' was expected";
    case Errc::expected_comma_or_brace: return "',' or '}' was expected";
    case Errc::trailing_characters: return "there is text after the document";
    case Errc::invalid_literal: return "not true, false or null";
    case Errc::invalid_number: return "not a number as JSON writes it";
    case Errc::number_out_of_range: return "the number is beyond the range of a double";
    case Errc::unterminated_string: return "the string has no closing quote";
    case Errc::control_character: return "a control character inside a string must be escaped";
    case Errc::invalid_escape: return "an unknown escape after a backslash";
    case Errc::invalid_unicode_escape: return "\\u needs four hexadecimal digits";
    case Errc::invalid_utf8: return "the text is not valid UTF-8";
    case Errc::too_deep: return "arrays and objects are nested too deeply";
    case Errc::too_many_nodes: return "the document has too many values";
    case Errc::non_finite_number: return "infinity and NaN cannot be written as JSON";
    }
    return "unknown error";
}

Position locate(std::string_view text, size_t offset) noexcept {
    if (offset > text.size()) offset = text.size();
    Position position;
    for (size_t i = 0; i < offset; ++i) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        if (c == '\n') {
            ++position.line;
            position.column = 1;
        } else if ((c & 0xC0) != 0x80) {   // continuation bytes belong to the code point before them
            ++position.column;
        }
    }
    return position;
}

Document::Document(Document&& other) noexcept
    : block_(std::exchange(other.block_, nullptr)),
      capacity_(std::exchange(other.capacity_, 0)),
      root_(std::exchange(other.root_, Value())),
      error_(std::exchange(other.error_, Error())) {}

Document& Document::operator=(Document&& other) noexcept {
    if (this != &other) {
        release();
        block_ = std::exchange(other.block_, nullptr);
        capacity_ = std::exchange(other.capacity_, 0);
        root_ = std::exchange(other.root_, Value());
        error_ = std::exchange(other.error_, Error());
    }
    return *this;
}

void Document::release() noexcept {
    std::free(block_);
    block_ = nullptr;
    capacity_ = 0;
    root_ = Value();
}

}  // namespace fp4::json
