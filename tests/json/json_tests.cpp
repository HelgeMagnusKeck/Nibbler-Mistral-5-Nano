// json_tests.cpp - the test program of the JSON component (src/json): conformance cases, the differential test
// against Python's json module, robustness against arbitrary bytes, and the speed measurements.
// usage: json_tests [conformance] [differential] [robustness] [attack] [speed]     no argument: all five
// Prints what it checked and exits with 0 when everything holds, with 1 otherwise.
#include "tests/json/check.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <sched.h>
#include <signal.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <cstdlib>
#include <cstring>
#include <vector>

namespace test {

std::string printable(std::string_view text, size_t limit) {
    std::string line;
    for (size_t i = 0; i < text.size() && i < limit; ++i) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        if (c >= 0x20 && c < 0x7F && c != '\\') {
            line += static_cast<char>(c);
        } else {
            char hex[8];
            std::snprintf(hex, sizeof hex, "\\x%02x", c);
            line += hex;
        }
    }
    if (text.size() > limit) line += "... (" + std::to_string(text.size()) + " bytes)";
    return line;
}

void report_failure(const char* file, int line, const char* what) {
    if (++counters.failures <= 20) {
        const char* name = std::strrchr(file, '\\');
        if (name == nullptr) name = std::strrchr(file, '/');
        std::printf("  FAILED %s:%d  %s\n      while: %s\n", name != nullptr ? name + 1 : file, line, what, context);
    }
}

bool check_text(std::string_view got, std::string_view expected, const char* file, int line, const char* what) {
    ++counters.checks;
    if (got == expected) return true;
    report_failure(file, line, what);
    if (counters.failures <= 20) {
        size_t same = 0;
        while (same < got.size() && same < expected.size() && got[same] == expected[same]) ++same;
        const size_t from = same > 40 ? same - 40 : 0;
        std::printf("      first difference at byte %zu\n      got      %s\n      expected %s\n", same,
                    printable(got.substr(from)).c_str(), printable(expected.substr(from)).c_str());
    }
    return false;
}

void append_utf8(std::string& text, unsigned code) {
    if (code < 0x80) {
        text += static_cast<char>(code);
    } else if (code < 0x800) {
        text += static_cast<char>(0xC0 | code >> 6);
        text += static_cast<char>(0x80 | (code & 0x3F));
    } else if (code < 0x10000) {
        text += static_cast<char>(0xE0 | code >> 12);
        text += static_cast<char>(0x80 | (code >> 6 & 0x3F));
        text += static_cast<char>(0x80 | (code & 0x3F));
    } else {
        text += static_cast<char>(0xF0 | code >> 18);
        text += static_cast<char>(0x80 | (code >> 12 & 0x3F));
        text += static_cast<char>(0x80 | (code >> 6 & 0x3F));
        text += static_cast<char>(0x80 | (code & 0x3F));
    }
}

std::string random_text(Random& random, size_t length, bool valid_utf8) {
    static constexpr unsigned corners[] = {0,      1,      0x1F,   0x20,   '"',    '\\',    '/',     0x7E,    0x7F,
                                           0x80,   0x7FF,  0x800,  0xD7FF, 0xE000, 0xFFFD,  0xFFFF,  0x10000, 0x10FFFF,
                                           0x2028, 0x2029, 0xE9,   0x4E2D, '\n',   '\t',    '\r',    '\b',    '\f'};
    std::string text;
    for (size_t i = 0; i < length; ++i) {
        const size_t kind = random.below(20);
        if (kind < 12) text += static_cast<char>('a' + random.below(26));
        else if (kind < 16) append_utf8(text, corners[random.below(std::size(corners))]);
        else if (kind < 17) append_utf8(text, static_cast<unsigned>(random.below(0x20)));
        else if (kind < 18) append_utf8(text, static_cast<unsigned>(0x80 + random.below(0xD000)));
        else if (kind < 19) append_utf8(text, static_cast<unsigned>(0x10000 + random.below(0x100000)));
        else if (valid_utf8) text += ' ';
        else text += static_cast<char>(random.below(256));   // any byte: mostly broken UTF-8
    }
    return text;
}

#ifdef _WIN32
Guarded::Guarded(size_t capacity) {
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    const size_t page = info.dwPageSize;
    const size_t body = (capacity / page + 1) * page;
    base_ = static_cast<char*>(VirtualAlloc(nullptr, body + 2 * page, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    DWORD before = 0;
    if (base_ == nullptr || !VirtualProtect(base_, page, PAGE_NOACCESS, &before) ||
        !VirtualProtect(base_ + page + body, page, PAGE_NOACCESS, &before)) {
        std::printf("cannot set up guarded memory\n");
        std::exit(1);
    }
    begin_ = base_ + page;
    end_ = begin_ + body;
    capacity_ = body;
}

Guarded::~Guarded() { VirtualFree(base_, 0, MEM_RELEASE); }
#else
Guarded::Guarded(size_t capacity) {
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const size_t body = (capacity / page + 1) * page;
    // all of it without access first, then the body opened: the page in front and the page behind stay closed
    void* const all = mmap(nullptr, body + 2 * page, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (all == MAP_FAILED || mprotect(static_cast<char*>(all) + page, body, PROT_READ | PROT_WRITE) != 0) {
        std::printf("cannot set up guarded memory\n");
        std::exit(1);
    }
    base_ = static_cast<char*>(all);
    begin_ = base_ + page;
    end_ = begin_ + body;
    capacity_ = body;
}

Guarded::~Guarded() { munmap(base_, static_cast<size_t>(end_ - base_) + static_cast<size_t>(begin_ - base_)); }
#endif

std::string_view Guarded::place(std::string_view text) const {
    char* const at = tail(text.size());
    std::memcpy(at, text.data(), text.size());
    return {at, text.size()};
}

#ifdef _WIN32
unsigned use_cores(bool fast) {
    ULONG length = 0;
    GetSystemCpuSetInformation(nullptr, 0, &length, GetCurrentProcess(), 0);
    if (length == 0) return 0;
    std::vector<unsigned char> buffer(length);
    if (!GetSystemCpuSetInformation(reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(buffer.data()), length, &length,
                                    GetCurrentProcess(), 0)) {
        return 0;
    }
    // Windows numbers the kinds of cores by efficiency class: the higher, the faster.
    const auto each = [&](auto&& f) {
        for (ULONG at = 0; at < length;) {
            const auto* info = reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(buffer.data() + at);
            if (info->Type == CpuSetInformation) f(info->CpuSet);
            at += info->Size;
        }
    };
    unsigned lowest = 255, highest = 0;
    each([&](const auto& cpu) {
        lowest = cpu.EfficiencyClass < lowest ? cpu.EfficiencyClass : lowest;
        highest = cpu.EfficiencyClass > highest ? cpu.EfficiencyClass : highest;
    });
    if (lowest >= highest) return 0;
    std::vector<ULONG> ids;
    each([&](const auto& cpu) {
        if (cpu.EfficiencyClass == (fast ? highest : lowest)) ids.push_back(cpu.Id);
    });
    if (!SetThreadSelectedCpuSets(GetCurrentThread(), ids.data(), static_cast<ULONG>(ids.size()))) return 0;
    SwitchToThread();   // the choice takes effect when the thread is scheduled next
    return static_cast<unsigned>(ids.size());
}

void use_all_cores() { SetThreadSelectedCpuSets(GetCurrentThread(), nullptr, 0); }

namespace {
LONG WINAPI on_fault(EXCEPTION_POINTERS* info) {
    std::printf("\nFAULT 0x%08lx at address %p\n   while: %s\n   input: %s\n", info->ExceptionRecord->ExceptionCode,
                info->ExceptionRecord->ExceptionAddress, context, printable(input, 400).c_str());
    std::fflush(stdout);
    TerminateProcess(GetCurrentProcess(), 1);
    return EXCEPTION_EXECUTE_HANDLER;
}
}  // namespace

void install_crash_handler() {
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
    SetUnhandledExceptionFilter(on_fault);
}
#else
namespace {
// The cores this thread may use, as they were before use_cores() narrowed them.
cpu_set_t all_cores;
bool all_cores_known = false;

// Linux tells the kinds of cores apart by capacity: 1024 for the fastest kind, less for the others. 0 where the
// kernel does not say (the file is there on Arm only).
long capacity_of(int cpu) {
    char path[64];
    std::snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cpu_capacity", cpu);
    long capacity = 0;
    if (std::FILE* file = std::fopen(path, "r")) {
        if (std::fscanf(file, "%ld", &capacity) != 1) capacity = 0;
        std::fclose(file);
    }
    return capacity;
}
}  // namespace

// Inside WSL every core reports the same capacity (Windows decides which real core a virtual one runs on), so
// this returns 0 there, as on a machine with one kind of core.
unsigned use_cores(bool fast) {
    if (!all_cores_known) {
        if (sched_getaffinity(0, sizeof all_cores, &all_cores) != 0) return 0;
        all_cores_known = true;
    }
    long lowest = 0, highest = 0;
    bool first = true;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &all_cores)) continue;
        const long capacity = capacity_of(cpu);
        lowest = first || capacity < lowest ? capacity : lowest;
        highest = first || capacity > highest ? capacity : highest;
        first = false;
    }
    if (lowest >= highest) return 0;
    cpu_set_t wanted;
    CPU_ZERO(&wanted);
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (CPU_ISSET(cpu, &all_cores) && capacity_of(cpu) == (fast ? highest : lowest)) CPU_SET(cpu, &wanted);
    }
    // 0: the calling thread. The kernel moves it to an allowed core before the call returns.
    if (sched_setaffinity(0, sizeof wanted, &wanted) != 0) return 0;
    return static_cast<unsigned>(CPU_COUNT(&wanted));
}

void use_all_cores() {
    if (all_cores_known) sched_setaffinity(0, sizeof all_cores, &all_cores);
}

namespace {
// Not what a signal handler should call (printf, memory), but the program is lost anyway and the two lines say
// which input did it.
void on_fault(int signal_number, siginfo_t* info, void*) {
    std::printf("\nFAULT signal %d touching address %p\n   while: %s\n   input: %s\n", signal_number, info->si_addr,
                context, printable(input, 400).c_str());
    std::fflush(stdout);
    _exit(1);
}
}  // namespace

void install_crash_handler() {
    // A stack of its own for the handler: a fault from running out of stack has none left to report on.
    static char handler_stack[1 << 16];
    stack_t stack{};
    stack.ss_sp = handler_stack;
    stack.ss_size = sizeof handler_stack;
    sigaltstack(&stack, nullptr);
    struct sigaction action {};
    action.sa_sigaction = on_fault;
    action.sa_flags = SA_SIGINFO | SA_ONSTACK;
    sigemptyset(&action.sa_mask);
    for (const int signal_number : {SIGSEGV, SIGBUS, SIGILL, SIGFPE}) sigaction(signal_number, &action, nullptr);
}
#endif

}  // namespace test

int main(int argc, char** argv) {
    test::install_crash_handler();
    std::setvbuf(stdout, nullptr, _IOFBF, 1 << 16);
    const auto wanted = [&](const char* part) {
        if (argc < 2) return true;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], part) == 0) return true;
        }
        return false;
    };
    const auto start = std::chrono::steady_clock::now();
    bool fast_enough = true;
    if (wanted("conformance")) test_conformance();
    std::fflush(stdout);
    if (wanted("differential")) test_differential(FP4_JSON_TEST_DIR "/cases.bin");
    std::fflush(stdout);
    if (wanted("robustness")) test_robustness();
    std::fflush(stdout);
    if (wanted("attack")) test_attack();
    std::fflush(stdout);
    if (wanted("speed")) fast_enough = test_speed();

    const bool passed = test::counters.failures == 0 && fast_enough;
    std::printf("\n%s: %zu checks, %zu failed%s, %.1f s\n", passed ? "PASSED" : "FAILED", test::counters.checks,
                test::counters.failures, fast_enough ? "" : ", a speed below its target", test::seconds_since(start));
    return passed ? 0 : 1;
}
