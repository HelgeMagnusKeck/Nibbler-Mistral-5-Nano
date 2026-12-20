// json.h - reading JSON for the server: a request body becomes a tree of 16-byte values in one arena, and a
// tree prints back in exactly the bytes of Python's json.dumps, the form the model was trained on.
// Strict RFC 8259. The design, the decisions and the measurements are in README.md in this folder.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace fp4::json {

enum class Type : uint8_t { null, boolean, number, string, array, object };

// Why a text was rejected, or a tree could not be printed.
enum class Errc : uint8_t {
    ok,
    input_too_large,             // more than 4 GiB of text
    out_of_memory,
    unexpected_end,              // the text ends inside a value
    expected_value,
    expected_key,                // also the comma before a closing brace
    expected_colon,
    expected_comma_or_bracket,   // inside an array
    expected_comma_or_brace,     // inside an object
    trailing_characters,         // something follows the document
    invalid_literal,             // not true, false or null
    invalid_number,
    number_out_of_range,         // beyond the range of a double
    unterminated_string,         // offset: its opening quote
    control_character,           // a raw byte below 0x20 inside a string
    invalid_escape,
    invalid_unicode_escape,
    invalid_utf8,
    too_deep,
    too_many_nodes,
    non_finite_number,           // dump(): infinity or NaN
};

// A short English sentence for a code, for logs and error replies.
const char* message(Errc code) noexcept;

struct Error {
    Errc code = Errc::ok;
    size_t offset = 0;   // byte offset into the text
    explicit operator bool() const noexcept { return code != Errc::ok; }
};

// Line and column of a byte offset, both from 1; the column counts code points. For error replies.
struct Position {
    size_t line = 1;
    size_t column = 1;
};
Position locate(std::string_view text, size_t offset) noexcept;

struct Member;
namespace detail {
struct Access;
}

// One JSON value: 16 bytes, trivially copyable, owns nothing. A value from Document::parse points into the
// document's arena and into the text that was parsed; both must outlive it. Asking a value for the wrong type
// is safe and gives the neutral answer (false, 0, empty), so walking a hostile request needs no checks for
// safety, only for meaning.
class Value {
public:
    constexpr Value() noexcept : kind_(Kind::null), size_(0), u_{.i = 0} {}

    // Values made by hand, for printing with dump(). Strings, items and members are referenced, not copied.
    static constexpr Value boolean(bool b) noexcept { return Value(b ? Kind::true_ : Kind::false_, 0, {.i = 0}); }
    static constexpr Value integer(int64_t i) noexcept { return Value(Kind::int64, 0, {.i = i}); }
    static constexpr Value real(double d) noexcept { return Value(Kind::real, 0, {.d = d}); }
    static constexpr Value string(std::string_view s) noexcept {
        return Value(Kind::string, static_cast<uint32_t>(s.size()), {.s = s.data()});
    }
    static Value array(std::span<const Value> items) noexcept;
    static Value object(std::span<const Member> members) noexcept;

    constexpr Type type() const noexcept {
        constexpr Type types[] = {Type::null,   Type::boolean, Type::boolean, Type::number, Type::number,
                                  Type::number, Type::string,  Type::array,   Type::object};
        return types[static_cast<size_t>(kind_)];
    }
    constexpr bool is_null() const noexcept { return kind_ == Kind::null; }
    constexpr bool is_bool() const noexcept { return kind_ == Kind::false_ || kind_ == Kind::true_; }
    constexpr bool is_number() const noexcept { return kind_ >= Kind::int64 && kind_ <= Kind::real; }
    constexpr bool is_string() const noexcept { return kind_ == Kind::string; }
    constexpr bool is_array() const noexcept { return kind_ == Kind::array; }
    constexpr bool is_object() const noexcept { return kind_ == Kind::object; }

    // Numbers. Text without fraction and exponent is an integer, as in Python: exact in an int64 when it fits,
    // otherwise kept as its digits (integer_text). Everything else is the nearest double.
    constexpr bool is_integer() const noexcept { return kind_ == Kind::int64 || kind_ == Kind::big_integer; }
    constexpr bool is_int64() const noexcept { return kind_ == Kind::int64; }
    constexpr bool is_real() const noexcept { return kind_ == Kind::real; }

    constexpr bool as_bool() const noexcept { return kind_ == Kind::true_; }
    constexpr int64_t as_int64() const noexcept { return kind_ == Kind::int64 ? u_.i : 0; }
    // Any number as the nearest double; always finite for a parsed value. 0.0 for everything else.
    double as_double() const noexcept;
    // The digits of an integer too large for an int64, with its sign; empty for everything else.
    constexpr std::string_view integer_text() const noexcept {
        return kind_ == Kind::big_integer ? std::string_view(u_.s, size_) : std::string_view();
    }
    // The text of a string, unescaped, valid UTF-8, not zero-terminated. Empty for everything else.
    constexpr std::string_view as_string() const noexcept {
        return kind_ == Kind::string ? std::string_view(u_.s, size_) : std::string_view();
    }

    // Elements of an array and members of an object, in the order of the text; empty for everything else.
    // An object holds each key once: a repeated key keeps its first place and takes the last value, as a
    // Python dict does.
    std::span<const Value> items() const noexcept;
    std::span<const Member> members() const noexcept;
    constexpr size_t size() const noexcept { return kind_ >= Kind::array ? size_ : 0; }

    // The member of an object with this key, or nullptr. A linear search: request objects are small.
    const Value* find(std::string_view key) const noexcept;
    // Member by key and element by index; a null value when there is none, so lookups chain.
    const Value& operator[](std::string_view key) const noexcept;
    const Value& operator[](size_t index) const noexcept;

private:
    friend struct detail::Access;
    enum class Kind : uint32_t { null, false_, true_, int64, big_integer, real, string, array, object };
    union Payload {
        int64_t i;
        double d;
        const char* s;
        const Value* a;
        const Member* m;
    };
    constexpr Value(Kind kind, uint32_t size, Payload payload) noexcept : kind_(kind), size_(size), u_(payload) {}

    Kind kind_;
    uint32_t size_;   // bytes of a string or big integer, elements of an array, members of an object
    Payload u_;
};

struct Member {
    std::string_view key;
    Value value;
};

static_assert(sizeof(Value) == 16 && sizeof(Member) == 32);

inline Value Value::array(std::span<const Value> items) noexcept {
    return Value(Kind::array, static_cast<uint32_t>(items.size()), {.a = items.data()});
}
inline Value Value::object(std::span<const Member> members) noexcept {
    return Value(Kind::object, static_cast<uint32_t>(members.size()), {.m = members.data()});
}
inline std::span<const Value> Value::items() const noexcept {
    return kind_ == Kind::array ? std::span<const Value>(u_.a, size_) : std::span<const Value>();
}
inline std::span<const Member> Value::members() const noexcept {
    return kind_ == Kind::object ? std::span<const Member>(u_.m, size_) : std::span<const Member>();
}

// The hard bound of nesting, for ParseOptions::max_depth and for dump().
inline constexpr uint32_t kMaxDepth = 1024;

struct ParseOptions {
    // Arrays and objects inside each other; deeper text is rejected. At most kMaxDepth.
    uint32_t max_depth = 256;
    // Array elements, object keys and member values together; more is rejected. Bounds the memory of a parse
    // to the size of the text plus about 34 bytes per node.
    uint32_t max_nodes = 1u << 20;
};

// A parsed text and the arena its tree lives in. Parsing again reuses the arena, so a document that is kept per
// connection allocates only when a text needs more room than any before it.
class Document {
public:
    Document() noexcept = default;
    ~Document() { release(); }
    Document(Document&& other) noexcept;
    Document& operator=(Document&& other) noexcept;
    Document(const Document&) = delete;
    Document& operator=(const Document&) = delete;

    // Reads one JSON text (UTF-8, at most 4 GiB). The tree keeps views into `text`, which must stay alive and
    // unchanged as long as the tree is used. On failure root() is null and error() says where and why.
    bool parse(std::string_view text, const ParseOptions& options = {}) noexcept;

    const Value& root() const noexcept { return root_; }
    const Error& error() const noexcept { return error_; }

    // Gives the arena back to the system; root() becomes null.
    void release() noexcept;
    // Bytes the arena holds at the moment.
    size_t capacity() const noexcept { return capacity_; }

private:
    void* block_ = nullptr;
    size_t capacity_ = 0;
    Value root_;
    Error error_;
};

// How dump() prints, with the meaning and the defaults of the arguments of Python's json.dumps.
struct DumpOptions {
    bool ensure_ascii = true;
    // Unset: ", " - or "," when indent is set, as in Python.
    std::optional<std::string_view> item_separator;
    // Unset: ": ".
    std::optional<std::string_view> key_separator;
    // Unset: one line. Otherwise the text of one level: "  " is Python's indent=2, "" its indent=0.
    std::optional<std::string_view> indent;
};

// Appends to `out` exactly the bytes json.dumps prints for the value. Fails, leaving `out` as it was, with
// non_finite_number for an infinity or NaN (Python's allow_nan=False), too_deep beyond kMaxDepth levels and
// out_of_memory.
Errc dump(const Value& value, std::string& out, const DumpOptions& options = {}) noexcept;

}  // namespace fp4::json
