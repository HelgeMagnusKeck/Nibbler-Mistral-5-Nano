// UTF-8 checking for the tokenizer: validation, the replacement of invalid bytes by U+FFFD (the same replacements
// as Python's bytes.decode("utf-8", "replace"): one U+FFFD per maximal invalid subpart) and the state of a decoder that
// is fed bytes in pieces.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace fp4::text {

// True if the bytes are valid UTF-8 (no overlong forms, no surrogates, nothing above U+10FFFF).
bool utf8_valid(std::string_view bytes);

// Appends `bytes` to `out` with each maximal invalid subpart replaced by U+FFFD (EF BF BD).
void utf8_sanitize(std::string_view bytes, std::string& out);

namespace detail {
// The sequence at s (avail > 0 bytes): kChar with *len its length, kInvalid with *len the bytes of the maximal invalid
// subpart (>= 1), or kIncomplete when all avail bytes are a valid but unfinished start (only if avail < 4).
enum class Seq : std::uint8_t { kChar, kInvalid, kIncomplete };
Seq utf8_sequence(const std::uint8_t* s, std::size_t avail, std::size_t* len);
}  // namespace detail

}  // namespace fp4::text
