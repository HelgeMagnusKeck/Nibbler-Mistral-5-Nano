// differential.cpp - Python's json module as the oracle. Reads cases.bin, written by gen_cases.py, and checks
// that the reader accepts exactly the texts Python accepts (with the documented differences applied by the
// generator) and that the printer reproduces Python's bytes for every stored setting of json.dumps.
#include "src/json/json.h"
#include "tests/json/check.h"

#include <cstring>
#include <optional>
#include <vector>

using namespace fp4::json;

namespace {

std::vector<char> read_file(const char* path) {
    std::vector<char> data;
    if (std::FILE* file = std::fopen(path, "rb")) {
        std::fseek(file, 0, SEEK_END);
        const long size = std::ftell(file);
        std::fseek(file, 0, SEEK_SET);
        data.resize(size > 0 ? static_cast<size_t>(size) : 0);
        if (std::fread(data.data(), 1, data.size(), file) != data.size()) data.clear();
        std::fclose(file);
    }
    return data;
}

// The little-endian records of cases.bin. Running off the end sets `intact` to false instead of reading on.
struct Cursor {
    const char* at;
    const char* end;
    bool intact = true;

    template <class T>
    T number() {
        T value{};
        if (static_cast<size_t>(end - at) < sizeof value) {
            intact = false;
            at = end;
            return value;
        }
        std::memcpy(&value, at, sizeof value);
        at += sizeof value;
        return value;
    }
    std::string_view bytes(size_t n) {
        if (static_cast<size_t>(end - at) < n) {
            intact = false;
            at = end;
            return {};
        }
        const std::string_view view(at, n);
        at += n;
        return view;
    }
    // A text that may be unset: length -1.
    std::optional<std::string_view> text() {
        const int32_t length = number<int32_t>();
        if (length < 0) return std::nullopt;
        return bytes(static_cast<size_t>(length));
    }
};

struct Group {
    std::string name;
    size_t accepted = 0;
    size_t rejected = 0;
};

}  // namespace

void test_differential(const char* cases_file) {
    std::printf("differential: Python's json module is the oracle\n");
    const std::vector<char> file = read_file(cases_file);
    Cursor cursor{file.data(), file.data() + file.size()};
    const bool magic = cursor.bytes(8) == "FP4JCASE";
    const uint32_t version = cursor.number<uint32_t>();
    const uint32_t count = cursor.number<uint32_t>();
    const uint32_t group_count = cursor.number<uint32_t>();
    CHECK(magic && version == 1 && cursor.intact);
    if (!magic || version != 1 || !cursor.intact) {
        std::printf("  cannot read %s - write it with: python -I gen_cases.py\n", cases_file);
        return;
    }
    std::vector<Group> groups(group_count);
    for (Group& group : groups) group.name = cursor.bytes(cursor.number<uint8_t>());

    static const test::Guarded memory(1 << 20);
    Document document, again;
    std::string out, second;
    size_t outputs = 0, largest = 0;
    for (uint32_t index = 0; index < count && cursor.intact; ++index) {
        const uint32_t length = cursor.number<uint32_t>();
        const bool valid = cursor.number<uint8_t>() != 0;
        const uint8_t output_count = cursor.number<uint8_t>();
        const uint16_t group_index = cursor.number<uint16_t>();
        const std::string_view input = cursor.bytes(length);
        if (!cursor.intact || group_index >= groups.size() || length > memory.capacity()) {
            cursor.intact = false;
            break;
        }
        Group& group = groups[group_index];
        std::snprintf(test::context, sizeof test::context, "case %u (%s, Python %s it): %s", index, group.name.c_str(),
                      valid ? "reads" : "rejects", test::printable(input, 120).c_str());
        largest = length > largest ? length : largest;

        // The text ends at an inaccessible page: any read past it is a fault.
        const std::string_view text = memory.place(input);
        const bool ok = document.parse(text);
        CHECK(ok == valid);
        if (ok) {
            ++group.accepted;
        } else {
            ++group.rejected;
            CHECK(document.error().code != Errc::ok && document.error().offset <= text.size());
            CHECK(document.root().is_null());
        }

        for (uint8_t i = 0; i < output_count; ++i) {
            DumpOptions options;
            options.ensure_ascii = cursor.number<uint8_t>() != 0;
            options.item_separator = cursor.text();
            options.key_separator = cursor.text();
            options.indent = cursor.text();
            const std::string_view expected = cursor.bytes(cursor.number<uint32_t>());
            if (!ok || !cursor.intact) continue;
            out.clear();
            CHECK(dump(document.root(), out, options) == Errc::ok);
            CHECK_TEXT(out, expected);
            ++outputs;
        }
        if (ok) {
            // What was printed reads back as the same tree.
            out.clear();
            CHECK(dump(document.root(), out, {.ensure_ascii = false}) == Errc::ok);
            CHECK(again.parse(out));
            second.clear();
            CHECK(dump(again.root(), second, {.ensure_ascii = false}) == Errc::ok);
            CHECK_TEXT(second, out);
        }
    }
    CHECK(cursor.intact && cursor.at == cursor.end);

    size_t accepted = 0, rejected = 0;
    for (const Group& group : groups) {
        std::printf("  %-10s %5zu accepted, %5zu rejected, as Python does\n", group.name.c_str(), group.accepted,
                    group.rejected);
        accepted += group.accepted;
        rejected += group.rejected;
    }
    std::printf("  %zu texts (up to %zu bytes): %zu accepted, %zu rejected; %zu printed forms equal to json.dumps;\n"
                "  every accepted text printed, read again and printed again without a change\n",
                accepted + rejected, largest, accepted, rejected, outputs);
}
