// cpu_try.cpp - throw-away probe 2: does PMCCNTR_EL0 count cycles for a pinned thread, and how fine is CNTVCT?
#include <windows.h>

#include <intrin.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>

int main() {
    LARGE_INTEGER f, a, b;
    QueryPerformanceFrequency(&f);
    for (DWORD lp : {19u, 9u, 14u, 0u}) {
        SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR(1) << lp);
        Sleep(1);
        for (int rep = 0; rep < 3; ++rep) {
            QueryPerformanceCounter(&a);
            uint64_t c0 = _ReadStatusReg(ARM64_CNTVCT), p0 = _ReadStatusReg(ARM64_PMCCNTR_EL0);
            do { QueryPerformanceCounter(&b); } while (b.QuadPart - a.QuadPart < f.QuadPart / 20);
            uint64_t c1 = _ReadStatusReg(ARM64_CNTVCT), p1 = _ReadStatusReg(ARM64_PMCCNTR_EL0);
            double sec = double(b.QuadPart - a.QuadPart) / double(f.QuadPart);
            std::printf("lp %2lu now on %2lu: CNTVCT %.0f /s, PMCCNTR %.0f /s (raw p0 %llu p1 %llu)\n", lp,
                        GetCurrentProcessorNumber(), double(c1 - c0) / sec, double(int64_t(p1 - p0)) / sec,
                        (unsigned long long)p0, (unsigned long long)p1);
        }
        // Resolution of CNTVCT: distinct deltas between back-to-back reads.
        uint64_t hist[64] = {};
        uint64_t minpos = ~0ull, prev = _ReadStatusReg(ARM64_CNTVCT);
        for (int i = 0; i < 1000000; ++i) {
            uint64_t t = _ReadStatusReg(ARM64_CNTVCT), d = t - prev;
            prev = t;
            if (d < 64) ++hist[d];
            if (d != 0 && d < minpos) minpos = d;
        }
        std::printf("  CNTVCT back-to-back deltas: smallest non-zero %llu;", (unsigned long long)minpos);
        for (int i = 0; i < 64; ++i)
            if (hist[i]) std::printf(" %d:%llu", i, (unsigned long long)hist[i]);
        std::printf("\n");
        // The same for QPC.
        uint64_t qh[8] = {};
        QueryPerformanceCounter(&a);
        for (int i = 0; i < 1000000; ++i) {
            QueryPerformanceCounter(&b);
            uint64_t d = uint64_t(b.QuadPart - a.QuadPart);
            a = b;
            ++qh[d < 7 ? d : 7];
        }
        std::printf("  QPC back-to-back deltas (ticks of 100 ns):");
        for (int i = 0; i < 8; ++i) std::printf(" %d:%llu", i, (unsigned long long)qh[i]);
        std::printf("\n");
    }
    return 0;
}
