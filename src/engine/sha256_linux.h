// sha256_linux.h - SHA-256 for the Linux build, on the Arm SHA2 instructions (the GB10's and the N1X's cores have
// them): the checksum of the dense_w4 side file at the start (core.cpp w4_open). Windows asks CNG (BCrypt) instead;
// there is no OpenSSL in the server. 1.6 GB/s on one core under WSL (tests/engine/sha256_tests.cpp measures it): half
// a second for the 0.76 GB side file once it is read.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

namespace fp4::engine {

class Sha256 {
public:
    void update(const void* data, size_t bytes) noexcept;
    // The digest; the object is used up afterwards.
    void finish(uint8_t digest[32]) noexcept;

private:
    uint32_t state_[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                          0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint64_t bytes_ = 0;      // the message's length so far
    uint8_t block_[64];       // the bytes of a block not yet full (bytes_ % 64 of them)
};

// 64 lower-case hex digits
std::string sha256_hex(const uint8_t digest[32]);

// SHA-256 of a file, lower-case hex; empty when it cannot be opened or read.
std::string sha256_file_hex(const std::filesystem::path& p);

}  // namespace fp4::engine
