// check.h - what the parts of json_tests share: counted checks, memory with inaccessible pages around it, a
// clock and a small random number generator. One program, one thread: the counters are plain globals.
#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>

namespace test {

struct Counters {
    size_t checks = 0;
    size_t failures = 0;
};
inline Counters counters;

// What is being tested right now; printed when the program faults inside the code under test.
inline char context[256] = "";
// The bytes the code under test is working on, where a text per input would cost too much; printed on a fault too.
inline std::string_view input;

// Text as one printable line: everything outside printable ASCII as \xNN, cut after `limit` bytes.
std::string printable(std::string_view text, size_t limit = 200);

void report_failure(const char* file, int line, const char* what);

// Counts a check and prints the first failures of a run in full.
#define CHECK(condition)                                                    \
    do {                                                                    \
        ++::test::counters.checks;                                          \
        if (!(condition)) ::test::report_failure(__FILE__, __LINE__, #condition); \
    } while (0)

// The same for two texts, showing both when they differ.
bool check_text(std::string_view got, std::string_view expected, const char* file, int line, const char* what);
#define CHECK_TEXT(got, expected) ::test::check_text((got), (expected), __FILE__, __LINE__, #got)

// A stretch of memory between two pages that cannot be touched: a read or write one byte before or behind what
// the code under test was given ends the program with an access violation instead of going unnoticed.
class Guarded {
public:
    explicit Guarded(size_t capacity);
    ~Guarded();
    Guarded(const Guarded&) = delete;
    Guarded& operator=(const Guarded&) = delete;

    size_t capacity() const { return capacity_; }
    // n bytes whose last byte is the last one before the page behind.
    char* tail(size_t n) const { return end_ - n; }
    // The first byte behind the page in front.
    char* head() const { return begin_; }
    // A copy of `text` that ends at the page behind.
    std::string_view place(std::string_view text) const;

private:
    char* base_ = nullptr;
    char* begin_ = nullptr;
    char* end_ = nullptr;
    size_t capacity_ = 0;
};

// Prints `context` and exits with 1 on an access violation instead of leaving a dialog on the screen.
void install_crash_handler();

inline double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// The fastest of `runs` calls of f, in seconds: the run the scheduler and the caches disturbed least.
template <class F>
double fastest(int runs, F&& f) {
    double best = 1e300;
    for (int i = 0; i < runs; ++i) {
        const auto start = std::chrono::steady_clock::now();
        f();
        const double t = seconds_since(start);
        if (t < best) best = t;
    }
    return best;
}

// xoshiro256**: fast, and the same sequence on every run.
class Random {
public:
    explicit Random(uint64_t seed) {
        for (uint64_t& word : s_) {   // splitmix64 spreads the seed
            seed += 0x9E3779B97F4A7C15u;
            uint64_t z = seed;
            z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9u;
            z = (z ^ z >> 27) * 0x94D049BB133111EBu;
            word = z ^ z >> 31;
        }
    }
    uint64_t next() {
        const uint64_t result = rotl(s_[1] * 5, 7) * 9;
        const uint64_t t = s_[1] << 17;
        s_[2] ^= s_[0];
        s_[3] ^= s_[1];
        s_[1] ^= s_[2];
        s_[0] ^= s_[3];
        s_[2] ^= t;
        s_[3] = rotl(s_[3], 45);
        return result;
    }
    // A number below n (n > 0). The slight bias of the modulo does not matter for tests.
    size_t below(size_t n) { return static_cast<size_t>(next() % n); }
    bool chance(unsigned percent) { return below(100) < percent; }

private:
    static uint64_t rotl(uint64_t x, int k) { return x << k | x >> (64 - k); }
    uint64_t s_[4];
};

// Lets the calling thread run only on this machine's performance cores (fast = true) or only on its efficiency
// cores, and returns how many those are; 0 if the machine has one kind only or Windows refuses. A measurement on
// a thread the scheduler is free to move mixes two machines.
unsigned use_cores(bool fast);
// Any core again.
void use_all_cores();

// Appends a code point as UTF-8.
void append_utf8(std::string& text, unsigned code);
// Text of `length` code points in which everything that needs care comes often: quotes, backslashes, control
// characters, the corners of UTF-8. Without valid_utf8 a twentieth of it is arbitrary bytes.
std::string random_text(Random& random, size_t length, bool valid_utf8);

}  // namespace test

// The parts of the test program; each prints what it checked. They count into test::counters.
void test_conformance();
void test_differential(const char* cases_file);
void test_robustness();
// The reviewer's attacks: the reader against references written independently of it (attack.cpp).
void test_attack();
// Returns false if a measured speed is below what the server needs.
bool test_speed();
