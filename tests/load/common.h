// common.h - what the load tests share: the check counter, timing, start-up + plan + arena + load in one call,
// and read-only views of the checkpoint files (an independent way to the bytes: the file cache, not the loader).
#pragma once

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "src/gpu/arena.h"
#include "src/gpu/gpu.h"
#include "src/gpu/stream.h"
#include "src/load/loader.h"

namespace fp4::test {

inline constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

using Clock = std::chrono::steady_clock;
inline double since(Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); }

struct Checks {
    int passed = 0, failed = 0;
    // Counts a check; prints the first 30 failures.
    bool expect(bool ok, const char* fmt, ...) {
        if (ok) {
            ++passed;
            return true;
        }
        if (++failed <= 30) {
            std::va_list ap;
            va_start(ap, fmt);
            std::printf("  FAIL ");
            std::vprintf(fmt, ap);
            std::printf("\n");
            va_end(ap);
        }
        return false;
    }
};

inline int die(const Error& e) {
    std::printf("ERROR: %s\nRESULT FAIL\n", e.message.c_str());
    return 1;
}

// Start-up, plan, arena (exactly the weights), load. Prints the load line.
struct Loaded {
    gpu::DeviceInfo device;
    gpu::MemoryCounters at_start;
    std::unique_ptr<gpu::Arena> arena;
    gpu::Stream stream;
    std::unique_ptr<load::Weights> weights;
    double plan_s = 0, arena_s = 0;
};

inline Result<Loaded> load_all(const load::LoadOptions& options) {
    Loaded l;
    auto d = gpu::start();
    if (!d) return std::unexpected(d.error());
    l.device = *d;
    std::printf("%s", gpu::describe(*d).c_str());
#ifdef _WIN32
    auto c = gpu::process_memory();
    if (!c) return std::unexpected(c.error());
    l.at_start = *c;
#endif   // Linux has no counters of a process's GPU memory (src/gpu/gpu.h): at_start stays zero
    auto t = Clock::now();
    auto plan = load::make_plan(options);
    if (!plan) return std::unexpected(plan.error());
    l.plan_s = since(t);
    t = Clock::now();
    auto arena = gpu::Arena::create(plan->device_bytes());
    if (!arena) return std::unexpected(arena.error());
    l.arena = std::move(*arena);
    l.arena_s = since(t);
    auto s = gpu::Stream::create();
    if (!s) return std::unexpected(s.error());
    l.stream = std::move(*s);
    auto w = load::load(std::move(*plan), *l.arena, l.stream.get());
    if (!w) return std::unexpected(w.error());
    l.weights = std::move(*w);
    std::printf("plan %.3f s, device block %.3f GiB allocated and committed in %.3f s\n", l.plan_s,
                l.arena->device_capacity() / kGiB, l.arena_s);
    std::printf("load:\n%s", l.weights->stats().text().c_str());
    return l;
}

// A whole file mapped read-only.
class FileView {
public:
#ifdef _WIN32
    explicit FileView(const std::filesystem::path& path) {
        file_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file_ == INVALID_HANDLE_VALUE) return;
        LARGE_INTEGER size{};
        GetFileSizeEx(file_, &size);
        size_ = static_cast<uint64_t>(size.QuadPart);
        map_ = CreateFileMappingW(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (map_) data_ = static_cast<const uint8_t*>(MapViewOfFile(map_, FILE_MAP_READ, 0, 0, 0));
    }
    ~FileView() {
        if (data_) UnmapViewOfFile(data_);
        if (map_) CloseHandle(map_);
        if (file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
    }
#else
    explicit FileView(const std::filesystem::path& path) {
        file_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (file_ < 0) return;
        struct stat st {};
        if (::fstat(file_, &st) != 0) return;
        size_ = static_cast<uint64_t>(st.st_size);
        void* p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, file_, 0);
        if (p != MAP_FAILED) data_ = static_cast<const uint8_t*>(p);
    }
    ~FileView() {
        if (data_) ::munmap(const_cast<uint8_t*>(data_), size_);
        if (file_ >= 0) ::close(file_);
    }
#endif
    FileView(const FileView&) = delete;
    FileView& operator=(const FileView&) = delete;
    const uint8_t* data() const { return data_; }
    uint64_t size() const { return size_; }

private:
#ifdef _WIN32
    HANDLE file_ = INVALID_HANDLE_VALUE;
    HANDLE map_ = nullptr;
#else
    int file_ = -1;
#endif
    const uint8_t* data_ = nullptr;
    uint64_t size_ = 0;
};

}  // namespace fp4::test
