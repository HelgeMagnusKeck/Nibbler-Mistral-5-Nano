// dump.cpp - prints a tree in exactly the bytes of Python's json.dumps: its separators, its indentation, its
// escapes and its float repr. The chat template puts tool definitions into the prompt with it.
#include "src/json/json.h"

#include "src/json/writer.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace fp4::json {
namespace {

// Collects output in a buffer on the stack and hands it to the string when it is full: the string grows by
// its own rule and no pointer into it is ever kept.
class Sink {
public:
    explicit Sink(std::string& out) noexcept : out_(out) {}

    // Room for n more bytes at cur(); n is at most kChunk.
    char* room(size_t n) {
        if (static_cast<size_t>(buffer_ + sizeof buffer_ - cur_) < n) flush();
        return cur_;
    }
    void advance(char* end) noexcept { cur_ = end; }

    void put(char c) {
        *room(1) = c;
        ++cur_;
    }

    void text(std::string_view t) {
        if (t.size() > kChunk) {   // a separator longer than the buffer: rare enough to go the slow way
            flush();
            out_.append(t);
            return;
        }
        std::memcpy(room(t.size()), t.data(), t.size());
        cur_ += t.size();
    }

    void string(std::string_view t, bool ascii) {
        put('"');
        while (!t.empty()) {
            size_t n = std::min(t.size(), kPiece);
            if (ascii && n < t.size()) {
                // Do not cut a UTF-8 sequence in two: the escaper would see two broken halves.
                for (int back = 0; back < 3 && n > 1 && (static_cast<unsigned char>(t[n]) & 0xC0) == 0x80; ++back) --n;
            }
            char* const at = room(escape_bound(n));
            advance(ascii ? escape_ascii(at, t.substr(0, n)) : escape(at, t.substr(0, n)));
            t.remove_prefix(n);
        }
        put('"');
    }

    void flush() {
        out_.append(buffer_, static_cast<size_t>(cur_ - buffer_));
        cur_ = buffer_;
    }

    static constexpr size_t kPiece = 2048;                    // string bytes escaped per step
    static constexpr size_t kChunk = escape_bound(kPiece);    // the most room() is asked for

private:
    std::string& out_;
    char buffer_[kChunk + 4096];
    char* cur_ = buffer_;
};

struct Format {
    bool ascii;
    bool indented;
    std::string_view item_separator;
    std::string_view key_separator;
    std::string_view indent;
};

void newline(Sink& sink, const Format& format, size_t level) {
    sink.put('\n');
    for (size_t i = 0; i < level; ++i) sink.text(format.indent);
}

// An array or object that is being printed, and how many of its children are done.
struct Open {
    const Value* container;
    size_t next;
};

Errc write(const Value& root, Sink& sink, const Format& format) {
    Open open[kMaxDepth];
    size_t depth = 0;
    const Value* value = &root;
    for (;;) {
        bool entered = false;
        switch (value->type()) {
        case Type::null: sink.text("null"); break;
        case Type::boolean: sink.text(value->as_bool() ? "true" : "false"); break;
        case Type::number: {
            char* const at = sink.room(kNumberRoom);
            if (value->is_int64()) {
                sink.advance(write_int(at, value->as_int64()));
            } else if (value->is_real()) {
                const double d = value->as_double();
                if (!std::isfinite(d)) return Errc::non_finite_number;
                sink.advance(write_double(at, d));
            } else {
                sink.text(value->integer_text());   // an integer beyond int64 prints as it was written
            }
            break;
        }
        case Type::string: sink.string(value->as_string(), format.ascii); break;
        case Type::array:
        case Type::object:
            if (value->size() == 0) {
                sink.text(value->is_array() ? "[]" : "{}");
                break;
            }
            if (depth == kMaxDepth) return Errc::too_deep;
            open[depth++] = {value, 0};
            sink.put(value->is_array() ? '[' : '{');
            if (format.indented) newline(sink, format, depth);
            entered = true;
            break;
        }

        if (!entered) {
            // A value is finished: close every container it was the last child of, then separate from the next.
            for (;;) {
                if (depth == 0) return Errc::ok;
                const Open& top = open[depth - 1];
                if (top.next < top.container->size()) break;
                --depth;
                if (format.indented) newline(sink, format, depth);
                sink.put(top.container->is_array() ? ']' : '}');
            }
            sink.text(format.item_separator);
            if (format.indented) newline(sink, format, depth);
        }

        Open& top = open[depth - 1];
        if (top.container->is_array()) {
            value = &top.container->items()[top.next++];
        } else {
            const Member& member = top.container->members()[top.next++];
            sink.string(member.key, format.ascii);
            sink.text(format.key_separator);
            value = &member.value;
        }
    }
}

}  // namespace

Errc dump(const Value& value, std::string& out, const DumpOptions& options) noexcept {
    const size_t before = out.size();
    try {
        // Python: with indent the default item separator loses its space, the line break follows it anyway.
        const Format format{options.ensure_ascii, options.indent.has_value(),
                            options.item_separator.value_or(options.indent ? "," : ", "),
                            options.key_separator.value_or(": "), options.indent.value_or("")};
        Sink sink(out);
        const Errc code = write(value, sink, format);
        if (code == Errc::ok) {
            sink.flush();
            return Errc::ok;
        }
        out.resize(before);
        return code;
    } catch (...) {   // only the string can throw: no memory for the text
        out.resize(before);
        return Errc::out_of_memory;
    }
}

}  // namespace fp4::json
