// utf8.cpp - checks a run of bytes for being UTF-8, sixteen at a time and without a branch per character.
// The reader calls it once for every string that has a byte beyond ASCII. The rules are those of
// utf8_sequence() in utf8.h; the test program compares the two on millions of texts.
#include "src/json/utf8.h"

#include <arm_neon.h>

#include <cstring>

namespace fp4::json::detail {
namespace {

// What can be wrong with two neighbouring bytes, one bit each. Every rule of UTF-8 is a rule about a byte and
// the one before it, except for the third and fourth byte of a long sequence: kTwoMore is their mark.
enum : uint8_t {
    kTooShort = 1 << 0,    // a lead byte, then something that is not a continuation byte
    kTooLong = 1 << 1,     // an ASCII byte, then a continuation byte
    kOverlong3 = 1 << 2,   // E0, then 80..9F: three bytes for a code point below U+0800
    kTooLarge = 1 << 3,    // F4..FF, then 90..BF: above U+10FFFF
    kSurrogate = 1 << 4,   // ED, then A0..BF: U+D800..U+DFFF
    kOverlong2 = 1 << 5,   // C0 or C1, then a continuation byte: two bytes for ASCII
    kOverlong4 = 1 << 6,   // F0, then 80..8F: four bytes for a code point below U+10000. Also F5..FF, then 80..8F.
    kTwoMore = 1 << 7,     // two continuation bytes in a row: right exactly where a long sequence asks for them
};

// A pair of bytes is looked up three times: by the high and by the low half of the first byte and by the high
// half of the second. Each table names the errors that half leaves possible; what all three name has happened.
constexpr uint8_t kAnyLow = kTooShort | kTooLong | kTwoMore;   // errors the low half of the first byte says nothing about

alignas(16) constexpr uint8_t kFirstHigh[16] = {
    kTooLong, kTooLong, kTooLong, kTooLong, kTooLong, kTooLong, kTooLong, kTooLong,   // 00..7F
    kTwoMore, kTwoMore, kTwoMore, kTwoMore,                                           // 80..BF
    kTooShort | kOverlong2,                                                           // C0..CF
    kTooShort,                                                                        // D0..DF
    kTooShort | kOverlong3 | kSurrogate,                                              // E0..EF
    kTooShort | kTooLarge | kOverlong4,                                               // F0..FF
};

alignas(16) constexpr uint8_t kFirstLow[16] = {
    kAnyLow | kOverlong2 | kOverlong3 | kOverlong4,   // C0, E0, F0
    kAnyLow | kOverlong2,                             // C1
    kAnyLow,
    kAnyLow,
    kAnyLow | kTooLarge,                              // F4
    kAnyLow | kTooLarge | kOverlong4,                 // F5 and up: no lead bytes at all
    kAnyLow | kTooLarge | kOverlong4,
    kAnyLow | kTooLarge | kOverlong4,
    kAnyLow | kTooLarge | kOverlong4,
    kAnyLow | kTooLarge | kOverlong4,
    kAnyLow | kTooLarge | kOverlong4,
    kAnyLow | kTooLarge | kOverlong4,
    kAnyLow | kTooLarge | kOverlong4,
    kAnyLow | kTooLarge | kOverlong4 | kSurrogate,    // ED
    kAnyLow | kTooLarge | kOverlong4,
    kAnyLow | kTooLarge | kOverlong4,
};

constexpr uint8_t kAfterAny = kTooLong | kOverlong2 | kTwoMore;   // errors every continuation byte can complete

alignas(16) constexpr uint8_t kSecondHigh[16] = {
    kTooShort, kTooShort, kTooShort, kTooShort, kTooShort, kTooShort, kTooShort, kTooShort,   // 00..7F
    kAfterAny | kOverlong3 | kOverlong4,                                                      // 80..8F
    kAfterAny | kOverlong3 | kTooLarge,                                                       // 90..9F
    kAfterAny | kSurrogate | kTooLarge,                                                       // A0..AF
    kAfterAny | kSurrogate | kTooLarge,                                                       // B0..BF
    kTooShort, kTooShort, kTooShort, kTooShort,                                               // C0..FF
};

// A block that ends inside a sequence has F0..FF third from its end, E0..FF second from its end or C0..FF at
// its end: these are the highest bytes that leave nothing open.
alignas(16) constexpr uint8_t kNothingOpen[16] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
                                                  0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xEF, 0xDF, 0xBF};

// The errors in `block`, given the block in front of it: a byte of the result is zero where all is in order.
inline uint8x16_t errors(uint8x16_t block, uint8x16_t before) noexcept {
    const uint8x16_t first = vextq_u8(before, block, 15);   // for every byte the one in front of it
    const uint8x16_t pair =
        vandq_u8(vandq_u8(vqtbl1q_u8(vld1q_u8(kFirstHigh), vshrq_n_u8(first, 4)),
                          vqtbl1q_u8(vld1q_u8(kFirstLow), vandq_u8(first, vdupq_n_u8(0x0F)))),
                 vqtbl1q_u8(vld1q_u8(kSecondHigh), vshrq_n_u8(block, 4)));
    // Two places behind E0..FF and three places behind F0..FF there must be a second continuation byte in a
    // row, and nowhere else may there be one. The saturating subtraction leaves bit 7 set for those leads only.
    const uint8x16_t third = vqsubq_u8(vextq_u8(before, block, 14), vdupq_n_u8(0xE0 - 0x80));
    const uint8x16_t fourth = vqsubq_u8(vextq_u8(before, block, 13), vdupq_n_u8(0xF0 - 0x80));
    const uint8x16_t asked = vandq_u8(vorrq_u8(third, fourth), vdupq_n_u8(kTwoMore));
    return veorq_u8(pair, asked);
}

bool all_utf8(const uint8_t* p, const uint8_t* const end) noexcept {
    uint8x16_t before = vdupq_n_u8(0);   // in front of the text: ASCII, nothing open
    uint8x16_t wrong = vdupq_n_u8(0);
    while (end - p >= 64) {
        const uint8x16_t a = vld1q_u8(p), b = vld1q_u8(p + 16), c = vld1q_u8(p + 32), d = vld1q_u8(p + 48);
        if (vmaxvq_u8(vorrq_u8(vorrq_u8(a, b), vorrq_u8(c, d))) < 0x80) {
            // 64 bytes of ASCII: all they can do wrong is follow an open sequence.
            wrong = vorrq_u8(wrong, vqsubq_u8(before, vld1q_u8(kNothingOpen)));
        } else {
            wrong = vorrq_u8(wrong, vorrq_u8(vorrq_u8(errors(a, before), errors(b, a)), vorrq_u8(errors(c, b), errors(d, c))));
        }
        before = d;
        p += 64;
    }
    for (; end - p >= 16; p += 16) {
        const uint8x16_t block = vld1q_u8(p);
        wrong = vorrq_u8(wrong, errors(block, before));
        before = block;
    }
    // The rest, filled up with zeros. As ASCII they also expose a sequence that the text leaves open at its
    // end, so this block is checked even when no byte is left for it.
    uint8_t rest[16] = {};
    std::memcpy(rest, p, static_cast<size_t>(end - p));
    wrong = vorrq_u8(wrong, errors(vld1q_u8(rest), before));
    return vmaxvq_u8(wrong) == 0;
}

}  // namespace

const uint8_t* first_invalid_utf8(const uint8_t* begin, const uint8_t* end) noexcept {
    if (all_utf8(begin, end)) return nullptr;
    // Where exactly is asked once per rejected text: one sequence at a time is fast enough for that.
    for (const uint8_t* p = begin; p != end;) {
        if (*p < 0x80) {
            ++p;
            continue;
        }
        const unsigned n = utf8_sequence(p, static_cast<size_t>(end - p));
        if (n == 0) return p;
        p += n;
    }
    return nullptr;   // utf8_sequence is the definition; the block check must never be stricter than it
}

}  // namespace fp4::json::detail
