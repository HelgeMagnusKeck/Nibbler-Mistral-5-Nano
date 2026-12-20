// sha256_tests.cpp - the Linux build's SHA-256 (src/engine/sha256_linux.h, Arm SHA2 instructions), CPU only: the
// FIPS 180-4 example messages, every length 0..300 and every way of feeding a message in two or more pieces against a
// plain C++ SHA-256 written here, and the speed on 256 MiB.
//   engine_sha256_tests            the checks
//   engine_sha256_tests <file>     also prints the file's checksum and the read + hash rate (compare with Windows:
//                                  Get-FileHash <file>, which is what core.cpp's CNG side computes)
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "src/engine/sha256_linux.h"

namespace {

long long g_checks = 0, g_fails = 0;
bool expect(bool ok, const char* what) {
    ++g_checks;
    if (!ok && ++g_fails <= 40) std::printf("  FAIL %s\n", what);
    return ok;
}

using fp4::engine::Sha256;
using fp4::engine::sha256_hex;

std::string fast(const void* p, size_t n) {
    Sha256 h;
    h.update(p, n);
    uint8_t d[32];
    h.finish(d);
    return sha256_hex(d);
}

// The reference: the standard's formulas word by word, no instructions of the CPU's own.
uint32_t rotr(uint32_t x, int n) { return x >> n | x << (32 - n); }
std::string plain(const uint8_t* msg, size_t n) {
    // the round constants: the first 32 bits of the fractional parts of the cube roots of the first 64 primes
    uint32_t k[64];
    int found = 0;
    for (int c = 2; found < 64; ++c) {
        bool prime = true;
        for (int d = 2; d * d <= c; ++d) prime = prime && c % d != 0;
        if (!prime) continue;
        // cube root of c by bisection on 128-bit integers: r = floor(cbrt(c) * 2^32)
        unsigned __int128 lo = 0, hi = static_cast<unsigned __int128>(8) << 32;
        while (hi - lo > 1) {
            const unsigned __int128 mid = (lo + hi) / 2;
            // mid^3 <= c * 2^96, without overflow: mid < 2^35, so mid^2 < 2^70 and (mid^2 >> 32) * mid < 2^73
            const unsigned __int128 sq = mid * mid;
            const unsigned __int128 want = static_cast<unsigned __int128>(c) << 96;
            const bool le = sq <= want / mid;
            if (le) lo = mid;
            else hi = mid;
        }
        k[found++] = static_cast<uint32_t>(lo);
    }
    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    std::vector<uint8_t> m(msg, msg + n);
    m.push_back(0x80);
    while (m.size() % 64 != 56) m.push_back(0);
    for (int i = 0; i < 8; ++i) m.push_back(static_cast<uint8_t>(static_cast<uint64_t>(n) * 8 >> (56 - 8 * i)));
    for (size_t b = 0; b < m.size(); b += 64) {
        uint32_t w[64];
        for (int t = 0; t < 16; ++t)
            w[t] = static_cast<uint32_t>(m[b + 4 * t]) << 24 | static_cast<uint32_t>(m[b + 4 * t + 1]) << 16 |
                   static_cast<uint32_t>(m[b + 4 * t + 2]) << 8 | m[b + 4 * t + 3];
        for (int t = 16; t < 64; ++t)
            w[t] = (rotr(w[t - 2], 17) ^ rotr(w[t - 2], 19) ^ w[t - 2] >> 10) + w[t - 7] +
                   (rotr(w[t - 15], 7) ^ rotr(w[t - 15], 18) ^ w[t - 15] >> 3) + w[t - 16];
        uint32_t s[8];
        std::memcpy(s, h, sizeof s);
        for (int t = 0; t < 64; ++t) {
            const uint32_t t1 = s[7] + (rotr(s[4], 6) ^ rotr(s[4], 11) ^ rotr(s[4], 25)) + ((s[4] & s[5]) ^ (~s[4] & s[6])) +
                                k[t] + w[t];
            const uint32_t t2 = (rotr(s[0], 2) ^ rotr(s[0], 13) ^ rotr(s[0], 22)) + ((s[0] & s[1]) ^ (s[0] & s[2]) ^ (s[1] & s[2]));
            for (int i = 7; i > 0; --i) s[i] = s[i - 1];
            s[4] += t1;
            s[0] = t1 + t2;
        }
        for (int i = 0; i < 8; ++i) h[i] += s[i];
    }
    uint8_t d[32];
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 4; ++j) d[4 * i + j] = static_cast<uint8_t>(h[i] >> (24 - 8 * j));
    return sha256_hex(d);
}

}  // namespace

int main(int argc, char** argv) {
    // FIPS 180-4 / NIST example messages
    struct Known {
        const char* msg;
        const char* sha;
    };
    const Known known[] = {
        {"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
        {"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
        {"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
         "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"},
        {"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
         "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"},
    };
    for (const Known& k : known) {
        expect(fast(k.msg, std::strlen(k.msg)) == k.sha, "an example message of the standard");
        expect(plain(reinterpret_cast<const uint8_t*>(k.msg), std::strlen(k.msg)) == k.sha,
               "the test's own plain SHA-256 on an example message");
    }
    {
        const std::string a(1000000, 'a');
        expect(fast(a.data(), a.size()) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
               "one million 'a'");
    }
    std::printf("standard messages: %lld checks, %lld failed\n", g_checks, g_fails);

    // every length 0..300 in one piece, and split at every point into two pieces
    std::vector<uint8_t> data(1 << 16);
    uint32_t x = 0x12345678u;
    for (uint8_t& b : data) x = x * 1664525u + 1013904223u, b = static_cast<uint8_t>(x >> 24);
    for (size_t n = 0; n <= 300; ++n) {
        const std::string want = plain(data.data(), n);
        expect(fast(data.data(), n) == want, "a message of 0..300 bytes");
        for (size_t cut = 0; cut <= n; ++cut) {
            Sha256 h;
            h.update(data.data(), cut);
            h.update(data.data() + cut, n - cut);
            uint8_t d[32];
            h.finish(d);
            expect(sha256_hex(d) == want, "a message in two pieces");
        }
    }
    // a long message in pieces of changing sizes (1..200 bytes, then blocks)
    {
        const std::string want = plain(data.data(), data.size());
        expect(fast(data.data(), data.size()) == want, "65,536 bytes at once");
        Sha256 h;
        size_t at = 0, step = 1;
        while (at < data.size()) {
            const size_t take = std::min(step, data.size() - at);
            h.update(data.data() + at, take);
            at += take;
            step = step % 200 + 1;
        }
        uint8_t d[32];
        h.finish(d);
        expect(sha256_hex(d) == want, "65,536 bytes in pieces of 1..200");
    }
    std::printf("lengths and pieces: %lld checks, %lld failed\n", g_checks, g_fails);

    {
        std::vector<uint8_t> big(256u << 20);
        for (size_t i = 0; i < big.size(); ++i) big[i] = static_cast<uint8_t>(i * 131 >> 3);
        double best = 0;
        for (int r = 0; r < 3; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            const std::string s = fast(big.data(), big.size());
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            best = std::max(best, big.size() / 1e9 / sec);
            expect(s.size() == 64, "a digest");
        }
        std::printf("speed: %.2f GB/s on 256 MiB in memory (best of 3, one core)\n", best);
    }
    if (argc > 1) {
        const auto t0 = std::chrono::steady_clock::now();
        const std::string s = fp4::engine::sha256_file_hex(argv[1]);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::error_code ec;
        const double gb = static_cast<double>(std::filesystem::file_size(argv[1], ec)) / 1e9;
        std::printf("file %s: sha256 %s (%.2f GB in %.2f s, %.2f GB/s with the read)\n", argv[1],
                    s.empty() ? "(unreadable)" : s.c_str(), gb, sec, sec > 0 ? gb / sec : 0.0);
        expect(!s.empty(), "the file can be read");
    }
    std::printf("%s: %lld checks, %lld failed\n", g_fails ? "FAIL" : "PASS", g_checks, g_fails);
    return g_fails ? 1 : 0;
}
