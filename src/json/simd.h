// simd.h - internal to src/json: the NEON steps the reader and the escaper share.
#pragma once

#include <arm_neon.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif

#include <cstdint>

namespace fp4::json::detail {

// Turns a byte-wise comparison result into 64 bits, four per byte, lowest byte first. NEON has no movemask;
// this narrowing shift is its cheapest stand-in.
inline uint64_t nibbles(uint8x16_t mask) noexcept {
    return vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(mask), 4)), 0);
}

// The index of the first byte that nibbles() marked; `bits` must not be zero. std::countr_zero says the same,
// but this compiler's library computes it on Arm64 with a loop of six steps: measured, that loop was two thirds
// of what an escape cost. The intrinsic is the two instructions rbit and clz.
#ifdef _MSC_VER
inline unsigned first_marked(uint64_t bits) noexcept { return _CountTrailingZeros64(bits) >> 2; }
#else
// GCC's builtin is the same two instructions.
inline unsigned first_marked(uint64_t bits) noexcept { return static_cast<unsigned>(__builtin_ctzll(bits)) >> 2; }
#endif

inline constexpr uint8_t kIndexFrom[32] = {0,    1,    2,    3,    4,    5,    6,    7,    8,    9,    10,
                                           11,   12,   13,   14,   15,   0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
                                           0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};

// The bytes of `block` from index `from` (0 to 16) on, moved to the front, zeros behind them. When a loop has
// shortened or lengthened what it wrote for the first bytes of a block, this is the rest for its new place:
// one table lookup instead of a second read of the text, which would reach beyond the block.
inline uint8x16_t rest_from(uint8x16_t block, unsigned from) noexcept {
    return vqtbl1q_u8(block, vld1q_u8(kIndexFrom + from));
}

}  // namespace fp4::json::detail
