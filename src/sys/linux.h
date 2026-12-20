// linux.h - the Linux build's small system calls under our own names: waiting on a word (futex), sleeping, the
// pause instruction, thread names, random bytes, the program's own path. Header only, included only from the
// Linux side of an #ifdef _WIN32 pair; the Windows side calls Win32 directly, as it always did.
#pragma once
#ifndef __linux__
#error "src/sys/linux.h is for the Linux build only"
#endif

#include <cerrno>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <string>

#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/random.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace fp4::sys {

// Sleeps while the 32-bit word at `word` still holds `seen`, until a wake on that address or `timeout_ms` passes
// (negative: no limit). Like WaitOnAddress it may return early for no reason: callers read the word again.
// Returns false only when the time ran out.
inline bool wait_on_word(const void* word, uint32_t seen, int timeout_ms = -1) noexcept {
    timespec ts{};
    timespec* limit = nullptr;
    if (timeout_ms >= 0) {
        ts.tv_sec = timeout_ms / 1000;
        ts.tv_nsec = static_cast<long>(timeout_ms % 1000) * 1'000'000L;
        limit = &ts;
    }
    const long r = syscall(SYS_futex, const_cast<void*>(word), FUTEX_WAIT_PRIVATE, seen, limit, nullptr, 0);
    return !(r == -1 && errno == ETIMEDOUT);
}
// The address is only a key (as with WakeByAddressAll): the word may already be gone when this runs.
inline void wake_all(const void* word) noexcept {
    syscall(SYS_futex, const_cast<void*>(word), FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
}
inline void wake_one(const void* word) noexcept {
    syscall(SYS_futex, const_cast<void*>(word), FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
}

inline void sleep_ms(unsigned ms) noexcept {
    timespec ts{static_cast<time_t>(ms / 1000), static_cast<long>(ms % 1000) * 1'000'000L};
    while (nanosleep(&ts, &ts) != 0 && errno == EINTR) {
    }
}
// Gives the rest of the time slice away (SwitchToThread).
inline void yield_thread() noexcept { sched_yield(); }
// The spin-wait hint (YieldProcessor). On these cores `yield` is a no-op that still tells the core it is spinning.
inline void cpu_pause() noexcept { __asm__ __volatile__("yield"); }

// Names the calling thread for debuggers and top -H. Linux keeps 15 bytes.
inline void name_thread(const char* name) noexcept {
    char n[16];
    size_t i = 0;
    for (; name[i] != '\0' && i < 15; ++i) n[i] = name[i];
    n[i] = '\0';
    pthread_setname_np(pthread_self(), n);
}

// Random bytes from the kernel. Returns false when the kernel gave fewer than asked for.
inline bool random_bytes(void* out, size_t n) noexcept {
    auto* p = static_cast<unsigned char*>(out);
    while (n > 0) {
        const ssize_t got = getrandom(p, n, 0);
        if (got < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        p += got;
        n -= static_cast<size_t>(got);
    }
    return true;
}

// The running program's file (GetModuleFileNameW). Empty when /proc is not there.
inline std::filesystem::path exe_path() {
    std::error_code ec;
    auto p = std::filesystem::read_symlink("/proc/self/exe", ec);
    return ec ? std::filesystem::path{} : p;
}

// Monotonic nanoseconds (QueryPerformanceCounter's job).
inline uint64_t monotonic_ns() noexcept {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1'000'000'000ull + static_cast<uint64_t>(ts.tv_nsec);
}

}  // namespace fp4::sys
