// arena.cpp - the device block in the share, the mapped host allocations, and the placement check.
#include "src/gpu/arena.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <map>

#ifndef _WIN32
#include <sys/mman.h>

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

#include "src/gpu/device_linux.h"
#endif

namespace fp4::gpu {

namespace {
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

#ifndef _WIN32
// Faults in every page of [p, p + bytes) by writing one byte of it (the kernel hands out zeroed pages), on up to
// `threads` threads. A single thread does ~2.4 GiB/s under WSL, 16 threads ~18 GiB/s (lab/pin).
void fault_in(uint8_t* p, size_t bytes, int threads, size_t page) {
    const size_t min_share = 256ull << 20;   // smaller allocations are not worth a thread
    const int n = static_cast<int>(std::clamp<size_t>(bytes / min_share, 1, static_cast<size_t>(threads)));
    auto touch = [p, page](size_t a, size_t b) {
        for (size_t o = a; o < b; o += page) reinterpret_cast<volatile uint8_t*>(p)[o] = 0;
    };
    if (n == 1) {
        touch(0, bytes);
        return;
    }
    const size_t per = (bytes / n + page - 1) / page * page;
    std::vector<std::thread> t;
    t.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i)
        t.emplace_back(touch, std::min(bytes, per * static_cast<size_t>(i)), std::min(bytes, per * static_cast<size_t>(i + 1)));
    for (auto& x : t) x.join();
}
#endif
}  // namespace

Result<std::unique_ptr<Arena>> Arena::create(size_t device_capacity) {
    std::unique_ptr<Arena> a(new Arena());
#ifdef _WIN32
    auto before = process_memory();
    if (!before) return std::unexpected(before.error());
    a->before_ = *before;
    const DeviceInfo& d = ::fp4::gpu::device();
    if (d.share_bytes == 0) return fail("Arena::create before gpu::start");
    auto used = adapter_dedicated_used();
    if (!used) return std::unexpected(used.error());
    // The share also holds the display's surfaces and the driver's reserve: lab/memory measured 29.70 GiB usable of
    // 32. This pre-check only catches the hopeless case (another process holds the share); verify() is the proof.
    const uint64_t free_share = d.share_bytes > *used ? d.share_bytes - *used : 0;
    if (device_capacity > free_share) {
        // The share to ask for: the block plus what the display and the driver keep (~2.3 GiB of 32), rounded up to
        // a multiple of 8 GB, at least 32 (the share the server has run with, AGENTS.md).
        const int want_gb = std::max(32, static_cast<int>(std::ceil((device_capacity / kGiB + 2.5) / 8.0)) * 8);
        const bool share_small = static_cast<double>(device_capacity) + 2.5 * kGiB > static_cast<double>(d.share_bytes);
        return fail("not enough GPU memory: the model needs {:.1f} GiB of the GPU's memory share, but only {:.1f} GiB of "
                    "the {:.1f} GiB share are free (other programs hold {:.1f} GiB). {}Set the GPU memory share in the "
                    "NVIDIA app > System > Advanced > GPU memory (set at least {} GB), then restart the computer",
                    device_capacity / kGiB, free_share / kGiB, d.share_bytes / kGiB, *used / kGiB,
                    share_small ? "" : "Close the other programs that use the GPU (another Nibbler server?) and start "
                                       "again, or give the GPU a larger share. ",
                    want_gb);
    }
#else
    // No share and no per-process counters: the room is what is free of the memory the GPU allocates from. As on
    // Windows this only catches the hopeless case. With unified memory the pinned allocations that follow come out
    // of the same room (the start's plan adds the two up); under WSL the figure counts lent Windows RAM as room, so
    // a block larger than the free part of the Windows share passes here and lies partly outside the share.
    const DeviceInfo& d = ::fp4::gpu::device();
    if (d.share_bytes == 0) return fail("Arena::create before gpu::start");
    auto pool = detail::memory_pool();
    if (!pool) return std::unexpected(pool.error());
    a->pool_used_before_ = pool->total - pool->free;
    // How the mapped memory is pinned (arena.h): read once here, so that a wrong value stops the start before the load.
    if (const char* e = std::getenv("NIBBLER_PIN_MODE"); e && *e) {
        const std::string_view m = e;
        if (m != "register" && m != "alloc") return fail("NIBBLER_PIN_MODE: {} (register or alloc)", m);
        a->pin_register_ = m == "register";
    }
    if (const char* e = std::getenv("NIBBLER_PIN_THREADS"); e && *e) {
        char* end = nullptr;
        const long n = std::strtol(e, &end, 10);
        if (*end || n < 1 || n > 256) return fail("NIBBLER_PIN_THREADS: {} (1..256)", e);
        a->pin_threads_ = static_cast<int>(n);
    } else {
        a->pin_threads_ = static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 16u));
    }
    if (const char* e = std::getenv("NIBBLER_PIN_HUGE"); e && *e) {
        if (std::string_view(e) != "0" && std::string_view(e) != "1") return fail("NIBBLER_PIN_HUGE: {} (0 or 1)", e);
        a->pin_huge_ = std::string_view(e) == "1";
    }
    if (device_capacity > pool->free)
        return fail("not enough GPU memory: the model needs {:.1f} GiB of GPU memory, but only {:.1f} GiB of the {:.1f} "
                    "GiB are free (other programs hold {:.1f} GiB). Close the other programs that use the memory "
                    "(another Nibbler server?) and start again{}",
                    device_capacity / kGiB, pool->free / kGiB, pool->total / kGiB, a->pool_used_before_ / kGiB,
                    pool->unified ? ". The GPU and all programs share this computer's memory; files the system keeps "
                                    "in memory are counted as free"
                                  : "");
#endif
    if (device_capacity > 0) {
        FP4_CUDA(cudaMalloc(&a->base_, device_capacity));
        a->capacity_ = device_capacity;
        // Commit every page now, so that the counters account for the whole block.
        FP4_CUDA(cudaMemset(a->base_, 0, device_capacity));
        FP4_CUDA(cudaDeviceSynchronize());
        note_held(static_cast<int64_t>(device_capacity), 0);
    }
    return a;
}

Arena::~Arena() {
#ifdef _WIN32
    for (const Allocation& x : allocations_)
        if (!x.device) cudaFreeHost(x.ptr), note_held(0, -static_cast<int64_t>(x.bytes));
#else
    for (const Allocation& x : allocations_) {
        if (x.device) continue;
        auto r = std::find_if(registered_.begin(), registered_.end(), [&](const Registered& g) { return g.ptr == x.ptr; });
        if (r == registered_.end()) {
            cudaFreeHost(x.ptr);
        } else {
            cudaHostUnregister(r->ptr);
            munmap(r->ptr, r->length);
        }
        note_held(0, -static_cast<int64_t>(x.bytes));
    }
#endif
    if (base_) cudaFree(base_), note_held(-static_cast<int64_t>(capacity_), 0);
}

Result<DevSpan> Arena::device(size_t bytes, size_t align, std::string_view tag) {
    std::lock_guard lock(mutex_);
    if (align == 0 || (align & (align - 1))) return fail("Arena::device({}): alignment {} is not a power of two", tag, align);
    const size_t start = (used_ + align - 1) & ~(align - 1);
    if (start + bytes > capacity_)
        return fail("Arena::device({}): {} bytes do not fit, {} of {} used", tag, bytes, used_, capacity_);
    used_ = start + bytes;
    void* p = static_cast<char*>(base_) + start;
    allocations_.push_back({std::string(tag), true, p, bytes});
    return DevSpan{p, bytes};
}

Result<HostSpan> Arena::mapped(size_t bytes, std::string_view tag) {
#ifndef _WIN32
    if (pin_register_) return mapped_registered(bytes, tag);
#endif
    void* host = nullptr;
    // Outside the lock: a 19 GiB cudaHostAlloc takes seconds, and device() must not wait for it.
    if (auto r = check(cudaHostAlloc(&host, bytes, cudaHostAllocMapped | cudaHostAllocPortable),
                       std::format("cudaHostAlloc({}, {:.3f} GiB)", tag, bytes / kGiB));
        !r)
        return std::unexpected(r.error());
    void* dev = nullptr;
    if (auto r = check(cudaHostGetDevicePointer(&dev, host, 0), "cudaHostGetDevicePointer"); !r) {
        cudaFreeHost(host);
        return std::unexpected(r.error());
    }
    std::lock_guard lock(mutex_);
    allocations_.push_back({std::string(tag), false, host, bytes});
    note_held(0, static_cast<int64_t>(bytes));
    return HostSpan{host, dev, bytes};
}

#ifndef _WIN32
// Anonymous memory, its pages faulted in by several threads, then pinned and mapped for the GPU in one call. The
// pinning itself (cudaHostRegister) is fast once the pages exist: 0.25-0.4 s for 8 GiB under WSL (lab/pin).
Result<HostSpan> Arena::mapped_registered(size_t bytes, std::string_view tag) {
    const size_t page = pin_huge_ ? (2ull << 20) : 4096;
    const size_t length = (std::max<size_t>(bytes, 1) + page - 1) / page * page;
    void* host = mmap(nullptr, length, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (host == MAP_FAILED)
        return fail("mmap({}, {:.3f} GiB): {} (NIBBLER_PIN_MODE=alloc pins with cudaHostAlloc instead)", tag,
                    length / kGiB, std::strerror(errno));
    // Pinned pages of a private mapping would be copied into a child at fork() (the server's children are made
    // with CLONE_VM and never fork, but nothing should copy 20 GiB by accident).
    (void)madvise(host, length, MADV_DONTFORK);
    if (pin_huge_) (void)madvise(host, length, MADV_HUGEPAGE);
    fault_in(static_cast<uint8_t*>(host), length, pin_threads_, 4096);
    if (auto r = check(cudaHostRegister(host, length, cudaHostRegisterMapped | cudaHostRegisterPortable),
                       std::format("cudaHostRegister({}, {:.3f} GiB) (NIBBLER_PIN_MODE=alloc pins with cudaHostAlloc "
                                   "instead)", tag, length / kGiB));
        !r) {
        munmap(host, length);
        return std::unexpected(r.error());
    }
    void* dev = nullptr;
    if (auto r = check(cudaHostGetDevicePointer(&dev, host, 0), "cudaHostGetDevicePointer"); !r) {
        cudaHostUnregister(host);
        munmap(host, length);
        return std::unexpected(r.error());
    }
    std::lock_guard lock(mutex_);
    allocations_.push_back({std::string(tag), false, host, bytes});
    registered_.push_back({host, length});
    note_held(0, static_cast<int64_t>(bytes));
    return HostSpan{host, dev, bytes};
}

std::string Arena::pin_how() const {
    return pin_register_ ? std::format("cudaHostRegister, pages faulted in by up to {} threads{}", pin_threads_,
                                       pin_huge_ ? ", huge pages asked for" : "")
                         : std::string("cudaHostAlloc (NIBBLER_PIN_MODE=alloc)");
}
#endif

size_t Arena::mapped_total() const {
    std::lock_guard lock(mutex_);
    size_t sum = 0;
    for (const Allocation& x : allocations_)
        if (!x.device) sum += x.bytes;
    return sum;
}

std::vector<Allocation> Arena::allocations() const {
    std::lock_guard lock(mutex_);
    return allocations_;
}

std::string Arena::budget() const {
    std::lock_guard lock(mutex_);
    struct Line {
        size_t order;
        bool device;
        size_t pieces = 0;
        uint64_t bytes = 0;
    };
    std::map<std::string, Line> lines;
    for (size_t i = 0; i < allocations_.size(); ++i) {
        const Allocation& x = allocations_[i];
        auto [it, fresh] = lines.try_emplace(x.tag, Line{i, x.device});
        it->second.pieces++;
        it->second.bytes += x.bytes;
    }
    std::vector<std::pair<std::string, Line>> sorted(lines.begin(), lines.end());
    std::sort(sorted.begin(), sorted.end(), [](auto& a, auto& b) { return a.second.order < b.second.order; });
    std::string out = std::format("  {:<34} {:>7} {:>8} {:>16} {:>9}\n", "allocation", "where", "pieces", "bytes", "GiB");
    uint64_t dev = 0, host = 0;
    for (auto& [tag, l] : sorted) {
        out += std::format("  {:<34} {:>7} {:>8} {:>16} {:>9.3f}\n", tag, l.device ? "device" : "mapped", l.pieces,
                           l.bytes, l.bytes / kGiB);
        (l.device ? dev : host) += l.bytes;
    }
    out += std::format("  {:<34} {:>7} {:>8} {:>16} {:>9.3f}   (block {:.3f} GiB, {:.3f} GiB unused)\n",
                       "total device", "", "", dev, dev / kGiB, capacity_ / kGiB, (capacity_ - used_) / kGiB);
    out += std::format("  {:<34} {:>7} {:>8} {:>16} {:>9.3f}\n", "total mapped", "", "", host, host / kGiB);
    return out;
}

Result<Placement> Arena::verify(uint64_t tolerance) const {
    Placement p;
#ifndef _WIN32
    // Nothing on Linux says where the block lies (gpu.h: process_memory). With unified memory there is one pool and
    // no "where"; under WSL a block past the Windows share spills as it does on Windows, unseen from here. The
    // report gives the pool's use, which all programs move, as information: nothing is concluded from it.
    (void)tolerance;
    auto pool = detail::memory_pool();
    if (!pool) return std::unexpected(pool.error());
    p.device_bytes = capacity_;
    p.mapped_bytes = mapped_total();
    p.share_bytes = pool->total;
    p.adapter_dedicated = pool->total - pool->free;
    p.checked = false;
    p.ok = true;
    p.report = std::format(
        "  device block {:.3f} GiB, mapped {:.3f} GiB: placement not checked ({})\n"
        "  the GPU allocates from {:.2f} GiB, in use by all programs now {:.2f} GiB ({:+.3f} GiB since before the "
        "block)\n",
        p.device_bytes / kGiB, p.mapped_bytes / kGiB,
        pool->unified ? "unified memory: one pool, no share to spill out of"
                      : "not unified, /dev/dxg: the Windows share and a spill out of it cannot be seen from Linux",
        p.share_bytes / kGiB, p.adapter_dedicated / kGiB,
        (static_cast<double>(p.adapter_dedicated) - static_cast<double>(pool_used_before_)) / kGiB);
    return p;
#else
    auto now = process_memory();
    if (!now) return std::unexpected(now.error());
    auto adapter = adapter_dedicated_used();
    if (!adapter) return std::unexpected(adapter.error());
    p.device_bytes = capacity_;
    p.mapped_bytes = mapped_total();
    p.before = before_;
    p.now = *now;
    p.dedicated_growth = static_cast<int64_t>(now->dedicated) - static_cast<int64_t>(before_.dedicated);
    p.shared_growth = static_cast<int64_t>(now->shared) - static_cast<int64_t>(before_.shared);
    p.spilled_bytes = static_cast<int64_t>(p.device_bytes) - p.dedicated_growth;
    p.share_bytes = ::fp4::gpu::device().share_bytes;
    p.adapter_dedicated = *adapter;
    const int64_t tol = static_cast<int64_t>(tolerance);
    const bool device_in_share = p.spilled_bytes <= tol && p.dedicated_growth <= static_cast<int64_t>(p.device_bytes) + tol;
    const bool shared_only_mapped = p.shared_growth <= static_cast<int64_t>(p.mapped_bytes) + tol;
    p.ok = device_in_share && shared_only_mapped;
    p.report = std::format(
        "  device block {:.3f} GiB: dedicated grew {:+.3f} GiB ({} -> {} B), not in dedicated {:+.3f} GiB (bound "
        "{:.3f}) -> {}\n"
        "  mapped {:.3f} GiB: shared grew {:+.3f} GiB ({} -> {} B), bound mapped + {:.3f} -> {}\n"
        "  share {:.2f} GiB, used by all processes now {:.2f} GiB\n",
        p.device_bytes / kGiB, p.dedicated_growth / kGiB, before_.dedicated, now->dedicated, p.spilled_bytes / kGiB,
        tolerance / kGiB, device_in_share ? "ok" : "SPILLED", p.mapped_bytes / kGiB, p.shared_growth / kGiB,
        before_.shared, now->shared, tolerance / kGiB, shared_only_mapped ? "ok" : "TOO MUCH SHARED",
        p.share_bytes / kGiB, p.adapter_dedicated / kGiB);
    return p;
#endif
}

}  // namespace fp4::gpu
