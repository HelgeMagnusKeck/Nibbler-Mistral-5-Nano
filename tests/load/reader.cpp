// reader.cpp - the read queue of src/load on its own, without a load: reads the first GiBs of the checkpoint the way
// the loader does (a ring of buffers, some reads in flight) and compares every block with the same bytes read an
// independent way (the mapped file). Also a read across the end of a file, and on Linux the two ways back from
// O_DIRECT: which one was taken is printed, and the bounce path is forced once with a ring the kernel cannot pin.
// Prints the read speed; with --speed nothing is compared, so the figure is the queue's alone.
//
// usage: load_reader [--gib N] [--buffers N] [--in-flight N] [--block MiB] [--dir folder] [--speed] [--pinned]
//                    [--buffered]
//   --pinned: the ring is pinned mapped CUDA memory from the arena, as in a load (opens a CUDA context: run it through
//             the GPU lock; on Linux NIBBLER_PIN_MODE chooses how it is pinned)
//   --buffered (Linux): without O_DIRECT, the way of a file system that refuses it
// Exit 0 = pass.
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <format>

#include "src/load/reader.h"
#include "tests/load/common.h"

#ifndef _WIN32
#include <signal.h>
#endif

using namespace fp4;

namespace {

// Whole pages of ordinary memory.
uint8_t* alloc_pages(size_t bytes) {
#ifdef _WIN32
    return static_cast<uint8_t*>(VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
    void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? nullptr : static_cast<uint8_t*>(p);
#endif
}

struct Block {
    uint32_t file;
    uint64_t offset;
    uint32_t bytes;   // asked for
    uint32_t need;    // must arrive (less than bytes only at the end of a file)
};

struct Run {
    double seconds = 0;
    uint64_t bytes = 0;
    size_t wrong = 0, failed = 0;
    std::string error;
};

// Reads `blocks` through `queue` into a ring of `buffers` buffers with `in_flight` reads under way; compares each
// one with `views` unless that is null.
Run read_all(load::ReadQueue& queue, const std::vector<Block>& blocks, uint8_t* ring, uint32_t buffers, uint32_t size,
             uint32_t in_flight, const std::vector<std::unique_ptr<test::FileView>>* views) {
    Run run;
    std::vector<uint32_t> block_of(buffers, 0);
    std::deque<uint32_t> free_buffers;
    for (uint32_t b = 0; b < buffers; ++b) free_buffers.push_back(b);
    std::vector<load::ReadQueue::Done> completions(buffers);
    size_t next = 0, done = 0;
    uint32_t reading = 0;
    const auto t0 = test::Clock::now();
    while (done < blocks.size()) {
        while (reading < in_flight && next < blocks.size() && !free_buffers.empty()) {
            const uint32_t b = free_buffers.front();
            free_buffers.pop_front();
            const Block& c = blocks[next];
            block_of[b] = static_cast<uint32_t>(next++);
            if (auto r = queue.submit(c.file, c.offset, c.bytes, ring + static_cast<size_t>(b) * size, b); !r) {
                run.error = r.error().message;
                return run;
            }
            ++reading;
        }
        auto got = queue.wait(completions);
        if (!got) {
            run.error = got.error().message;
            return run;
        }
        for (size_t i = 0; i < *got; ++i) {
            const load::ReadQueue::Done& d = completions[i];
            const Block& c = blocks[block_of[d.tag]];
            --reading;
            ++done;
            if (d.error != 0 || d.bytes != c.need) {
                if (run.failed++ == 0)
                    run.error = std::format("read at {} returned {} of {} bytes (error {})", c.offset, d.bytes, c.need, d.error);
            } else if (views != nullptr) {
                run.wrong += std::memcmp(ring + static_cast<size_t>(d.tag) * size, (*views)[c.file]->data() + c.offset, c.need) != 0;
            }
            run.bytes += d.bytes;
            free_buffers.push_back(d.tag);
        }
    }
    run.seconds = test::since(t0);
    return run;
}

#ifndef _WIN32
// The bounce test's ring starts read-only: the kernel cannot pin read-only pages to write into, so the direct read
// fails with EFAULT just as it does for a mapping it cannot pin at all. The copy out of the bounce buffer then
// faults, and this handler makes the ring writable so that the copy goes on.
uint8_t* g_guarded = nullptr;
size_t g_guarded_bytes = 0;
void on_fault(int, siginfo_t* info, void*) {
    auto* at = static_cast<uint8_t*>(info->si_addr);
    if (g_guarded != nullptr && at >= g_guarded && at < g_guarded + g_guarded_bytes &&
        ::mprotect(g_guarded, g_guarded_bytes, PROT_READ | PROT_WRITE) == 0)
        return;
    ::signal(SIGSEGV, SIG_DFL);   // any other fault is a real one
}

uint64_t page_cache_bytes() {
    std::FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    unsigned long long kib = 0;
    while (std::fgets(line, sizeof line, f))
        if (std::sscanf(line, "Cached: %llu", &kib) == 1) break;
    std::fclose(f);
    return kib * 1024;
}
#endif

}  // namespace

int main(int argc, char** argv) {
    double gib = 1.0;
    uint32_t buffers = 24, in_flight = 16, size = 4u << 20;
    bool speed = false, pinned = false, buffered = false;
    std::filesystem::path dir = model::dev_model_dir();
    for (int i = 1; i < argc; ++i) {
        const bool more = i + 1 < argc;
        if (!std::strcmp(argv[i], "--gib") && more) gib = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--buffers") && more) buffers = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (!std::strcmp(argv[i], "--in-flight") && more) in_flight = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (!std::strcmp(argv[i], "--block") && more) size = static_cast<uint32_t>(std::atoi(argv[++i])) << 20;
        else if (!std::strcmp(argv[i], "--dir") && more) dir = argv[++i];
        else if (!std::strcmp(argv[i], "--speed")) speed = true;
        else if (!std::strcmp(argv[i], "--pinned")) pinned = true;
        else if (!std::strcmp(argv[i], "--buffered")) buffered = true;
    }
    test::Checks ck;

    // The folder's safetensors files in name order, as the loader takes them.
    std::vector<std::filesystem::path> files;
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec))
        if (entry.is_regular_file() && entry.path().extension() == ".safetensors") files.push_back(entry.path());
    std::sort(files.begin(), files.end());
    if (files.empty()) return test::die({std::format("no .safetensors file in {}", dir.string())});
    std::vector<uint64_t> sizes;
    for (const auto& f : files) sizes.push_back(std::filesystem::file_size(f, ec));

    // The first `gib` GiB of the files, in blocks; the last block of a file reaches across its end.
    std::vector<Block> blocks;
    uint64_t planned = 0;
    const auto want = static_cast<uint64_t>(gib * test::kGiB);
    for (uint32_t f = 0; f < files.size() && planned < want; ++f)
        for (uint64_t off = 0; off < sizes[f] && planned < want; off += size) {
            const auto need = static_cast<uint32_t>(std::min<uint64_t>(size, sizes[f] - off));
            blocks.push_back({f, off, size, need});
            planned += need;
        }
    std::printf("%s: %zu files; reading %.2f GiB in %zu blocks of %u MiB, %u buffers, %u in flight, ring of %s\n",
                dir.string().c_str(), files.size(), planned / test::kGiB, blocks.size(), size >> 20, buffers, in_flight,
                pinned ? "pinned mapped CUDA memory" : "ordinary memory");

    const size_t ring_bytes = static_cast<size_t>(buffers) * size;
    uint8_t* ring = nullptr;
    std::unique_ptr<gpu::Arena> arena;   // --pinned: the ring comes from Arena::mapped, as the loader's does
    if (pinned) {
        auto d = gpu::start();
        if (!d) return test::die(d.error());
        auto a = gpu::Arena::create(0);
        if (!a) return test::die(a.error());
        arena = std::move(*a);
        auto span = arena->mapped(ring_bytes, "test: read ring");
        if (!span) return test::die(span.error());
        ring = static_cast<uint8_t*>(span->host);
#ifndef _WIN32
        std::printf("ring pinned with %s\n", arena->pin_how().c_str());
#endif
    } else {
        ring = alloc_pages(ring_bytes);
    }
    if (ring == nullptr) return test::die({"no memory for the ring"});
    std::memset(ring, 0, ring_bytes);

    std::vector<std::unique_ptr<test::FileView>> views;
    if (!speed) {
        for (const auto& f : files) views.push_back(std::make_unique<test::FileView>(f));
        for (auto& v : views) ck.expect(v->data() != nullptr, "cannot map a checkpoint file");
        if (ck.failed) return test::die({"the files cannot be mapped for the comparison"});
    }

    // ---- 1. the blocks, as the loader reads them
#ifndef _WIN32
    const uint64_t cache_before = page_cache_bytes();
#endif
#ifdef _WIN32
    (void)buffered;
    auto queue = load::ReadQueue::open(files, buffers);
#else
    auto queue = load::ReadQueue::open(files, buffers, !buffered);
#endif
    if (!queue) return test::die(queue.error());
    const Run run = read_all(**queue, blocks, ring, buffers, size, in_flight, speed ? nullptr : &views);
    if (!run.error.empty() && run.failed == 0) return test::die({run.error});
    ck.expect(run.failed == 0, "%zu reads failed; the first: %s", run.failed, run.error.c_str());
    ck.expect(run.bytes == planned, "read %llu bytes, planned %llu", (unsigned long long)run.bytes, (unsigned long long)planned);
    if (!speed) ck.expect(run.wrong == 0, "%zu blocks differ from the mapped file", run.wrong);
    std::printf("1. %.2f GiB in %.2f s = %.3f GB/s%s\n", run.bytes / test::kGiB, run.seconds,
                run.seconds > 0 ? run.bytes / run.seconds / 1e9 : 0.0,
                speed ? "" : " (each block compared with the mapped file on the way: not the queue's speed alone)");
#ifndef _WIN32
    const std::string path = (*queue)->how();
    std::printf("   read path: %s\n", path.c_str());
    if (buffered) ck.expect(path.find("O_DIRECT") == std::string::npos, "--buffered read with O_DIRECT");
    if (speed)   // with the comparison the mapped file fills the cache itself
        std::printf("   page cache: %+.2f GiB while reading (all programs)\n",
                    (static_cast<double>(page_cache_bytes()) - static_cast<double>(cache_before)) / test::kGiB);
#endif

    // ---- 2. a read across the end of a file comes back with the bytes that are there
    {
        const uint32_t f = static_cast<uint32_t>(files.size() - 1);
        const uint64_t off = sizes[f] > 8192 ? (sizes[f] - 4097) & ~uint64_t{4095} : 0;
        const std::vector<Block> tail = {{f, off, size, static_cast<uint32_t>(sizes[f] - off)}};
        const Run r = read_all(**queue, tail, ring, buffers, size, 1, speed ? nullptr : &views);
        ck.expect(r.error.empty() && r.failed == 0 && r.wrong == 0 && r.bytes == sizes[f] - off,
                  "the read across the end of the file: %llu bytes of %llu, %s", (unsigned long long)r.bytes,
                  (unsigned long long)(sizes[f] - off), r.error.c_str());
        std::printf("2. across the end of %s: %llu bytes of a %u byte request\n", files[f].filename().string().c_str(),
                    (unsigned long long)r.bytes, size);
    }
    queue->reset();

#ifndef _WIN32
    // ---- 3. the bounce path: a ring the kernel cannot pin for direct I/O (see on_fault)
    if (!pinned && !speed && !buffered) {
        const size_t n = std::min<size_t>(blocks.size(), 32);
        const std::vector<Block> some(blocks.begin(), blocks.begin() + static_cast<ptrdiff_t>(n));
        auto q2 = load::ReadQueue::open(files, buffers);
        if (!q2) return test::die(q2.error());
        struct sigaction action {};
        action.sa_sigaction = on_fault;
        action.sa_flags = SA_SIGINFO;
        ::sigaction(SIGSEGV, &action, nullptr);
        g_guarded = ring, g_guarded_bytes = ring_bytes;
        ::mprotect(ring, ring_bytes, PROT_READ);
        const Run r = read_all(**q2, some, ring, buffers, size, in_flight, &views);
        ::mprotect(ring, ring_bytes, PROT_READ | PROT_WRITE);
        g_guarded = nullptr;
        ::signal(SIGSEGV, SIG_DFL);
        const std::string how = (*q2)->how();
        std::printf("3. %zu blocks into a ring that cannot be pinned: %s\n", n, how.c_str());
        if (how.find("page cache") != std::string::npos) {
            // Without O_DIRECT nothing is pinned and there is no bounce path to take: the read itself meets the
            // read-only ring and fails.
            std::printf("   not tested here: the file system refuses O_DIRECT\n");
        } else {
            ck.expect(r.error.empty() && r.failed == 0 && r.wrong == 0, "the bounce path: %zu failed, %zu differ, %s", r.failed,
                      r.wrong, r.error.c_str());
            ck.expect(how.find("bounce") != std::string::npos, "the ring that cannot be pinned was not read through a bounce buffer");
        }
    }
#endif

    std::printf("%d checks passed, %d failed\nRESULT %s\n", ck.passed, ck.failed, ck.failed ? "FAIL" : "PASS");
    std::fflush(stdout);
    return ck.failed ? 1 : 0;
}
