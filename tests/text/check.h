// Shared helpers of the tokenizer tests: pass/fail counting, files, timing, the loaded tokenizer.
#pragma once

#ifdef _WIN32
#include <windows.h>
#else
#include <sched.h>
#endif

#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "src/text/tokenizer.h"

namespace fp4::text::test {

struct Tally {
    long long checks = 0;
    long long fails = 0;
};
inline Tally g_tally;

// Counts a check; prints the message only when it fails (at most 20 failure lines per run).
inline bool expect(bool ok, const char* fmt, ...) {
    ++g_tally.checks;
    if (ok) return true;
    if (++g_tally.fails <= 20) {
        std::va_list ap;
        va_start(ap, fmt);
        std::printf("  FAIL ");
        std::vprintf(fmt, ap);
        std::printf("\n");
        va_end(ap);
    }
    return false;
}

inline bool read_all(const std::string& path, std::string& out) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    out.clear();
    char buf[1 << 16];
    std::size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) out.append(buf, n);
    std::fclose(f);
    return true;
}

inline double now_s() {
    using C = std::chrono::steady_clock;
    return std::chrono::duration<double>(C::now().time_since_epoch()).count();
}

// First index where two id lists differ (or the shorter length).
inline std::size_t first_difference(const std::vector<TokenId>& a, const std::vector<TokenId>& b) {
    std::size_t i = 0;
    while (i < a.size() && i < b.size() && a[i] == b[i]) ++i;
    return i;
}

#ifdef _WIN32
// Pins the calling thread to one core of the fastest kind (the N1X has two kinds of cores) while it lives, so that
// speed runs compare; `what` says which core.
struct Pin {
    DWORD_PTR old = 0;
    std::string what = "not pinned";
    Pin() {
        ULONG len = 0;
        GetSystemCpuSetInformation(nullptr, 0, &len, GetCurrentProcess(), 0);
        std::vector<char> buf(len);
        if (len == 0 || !GetSystemCpuSetInformation(reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(buf.data()), len, &len,
                                                    GetCurrentProcess(), 0))
            return;
        int best_class = -1, best_index = -1, cores = 0;
        for (ULONG at = 0; at < len;) {
            const auto* e = reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(buf.data() + at);
            if (e->Type == CpuSetInformation && e->CpuSet.Group == 0) {
                ++cores;
                if (e->CpuSet.EfficiencyClass >= best_class) {  // the last core of the fastest class
                    best_class = e->CpuSet.EfficiencyClass;
                    best_index = e->CpuSet.LogicalProcessorIndex;
                }
            }
            at += e->Size;
        }
        if (best_index < 0) return;
        old = SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR{1} << best_index);
        if (old != 0)
            what = "pinned to core " + std::to_string(best_index) + " of " + std::to_string(cores) +
                   " (efficiency class " + std::to_string(best_class) + ", the fastest kind)";
    }
    ~Pin() {
        if (old != 0) SetThreadAffinityMask(GetCurrentThread(), old);
    }
    Pin(const Pin&) = delete;
    Pin& operator=(const Pin&) = delete;
};

// How busy all cores of the machine were between construction and busy() (0 to 1): other agents share this machine.
struct MachineLoad {
    ULONGLONG idle0 = 0, total0 = 0;
    static void sample(ULONGLONG& idle, ULONGLONG& total) {
        FILETIME i, k, u;
        GetSystemTimes(&i, &k, &u);
        const auto v = [](FILETIME f) { return (static_cast<ULONGLONG>(f.dwHighDateTime) << 32) | f.dwLowDateTime; };
        idle = v(i);
        total = v(k) + v(u);  // kernel time includes idle time
    }
    MachineLoad() { sample(idle0, total0); }
    double busy() const {
        ULONGLONG idle, total;
        sample(idle, total);
        const double t = static_cast<double>(total - total0);
        return t > 0 ? 1.0 - static_cast<double>(idle - idle0) / t : 0.0;
    }
};
#else
// The same two for Linux. The kernel tells the kinds of cores apart by cpu_capacity (1024 for the fastest kind, less
// for the others; the file is missing where all cores are one kind). Inside WSL every core reports 1024: Windows
// decides there which real core a virtual one runs on.
struct Pin {
    cpu_set_t old;
    bool pinned = false;
    std::string what = "not pinned";
    Pin() {
        if (sched_getaffinity(0, sizeof old, &old) != 0) return;
        long best_capacity = -1;
        int best_index = -1, cores = 0;
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (!CPU_ISSET(c, &old)) continue;
            ++cores;
            long capacity = 0;
            char path[64];
            std::snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cpu_capacity", c);
            if (std::FILE* f = std::fopen(path, "r")) {
                if (std::fscanf(f, "%ld", &capacity) != 1) capacity = 0;
                std::fclose(f);
            }
            if (capacity >= best_capacity) {  // the last core of the fastest kind
                best_capacity = capacity;
                best_index = c;
            }
        }
        if (best_index < 0) return;
        cpu_set_t one;
        CPU_ZERO(&one);
        CPU_SET(best_index, &one);
        if (sched_setaffinity(0, sizeof one, &one) != 0) return;  // 0: the calling thread
        pinned = true;
        what = "pinned to core " + std::to_string(best_index) + " of " + std::to_string(cores) + " (capacity " +
               std::to_string(best_capacity) + ", the fastest kind)";
    }
    ~Pin() {
        if (pinned) sched_setaffinity(0, sizeof old, &old);
    }
    Pin(const Pin&) = delete;
    Pin& operator=(const Pin&) = delete;
};

// /proc/stat's first line: the ticks all cores spent as user, nice, system, idle, iowait, irq, softirq, steal.
struct MachineLoad {
    unsigned long long idle0 = 0, total0 = 0;
    static void sample(unsigned long long& idle, unsigned long long& total) {
        unsigned long long v[8] = {};
        if (std::FILE* f = std::fopen("/proc/stat", "r")) {
            if (std::fscanf(f, "cpu %llu %llu %llu %llu %llu %llu %llu %llu", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5],
                            &v[6], &v[7]) != 8)
                for (auto& x : v) x = 0;
            std::fclose(f);
        }
        idle = v[3] + v[4];  // waiting for a disk is not work
        total = 0;
        for (const auto x : v) total += x;
    }
    MachineLoad() { sample(idle0, total0); }
    double busy() const {
        unsigned long long idle, total;
        sample(idle, total);
        const double t = static_cast<double>(total - total0);
        return t > 0 ? 1.0 - static_cast<double>(idle - idle0) / t : 0.0;
    }
};
#endif

// The model folder: the first argument that is not a section name, else NIBBLER_MODEL_DIR, else this machine's copy.
inline std::string default_model_dir() {
    const char* d = std::getenv("NIBBLER_MODEL_DIR");
    return d != nullptr && *d != '\0' ? std::string(d) : std::string("D:/Models/Mistral-5-Nano-95B-A7B-Preview");
}

// The test sections; each prints one or more summary lines.
void test_tekken_goldens(const Tokenizer& tok, const std::string& repo);
void test_reference_goldens(const Tokenizer& tok, const std::string& dir);
void test_properties(const Tokenizer& tok);
void test_speed(const Tokenizer& tok, const std::string& repo, const std::string& dir);

}  // namespace fp4::text::test
