// pin.cu - Linux: how fast can the loader get ~20 GiB of host memory the GPU reads (the n-gram table and the
// embedding), and does the way it is pinned change how fast the GPU gathers rows from it afterwards? Issues #6/#7:
// on a DGX Spark one cudaHostAlloc of the 20.3 GiB took ~6.5 s of a 9.9 s load.
//
// usage: lab_pin alloc   <GiB> [pieces] [threads]           cudaHostAlloc(Mapped|Portable), `pieces` calls on `threads`
//        lab_pin reg     <GiB> [fill threads] [huge 0|1] [reg pieces] [reg threads]
//                                                           mmap, MADV_HUGEPAGE (huge), pages written by threads,
//                                                           then cudaHostRegister(Mapped|Portable) in pieces
//        lab_pin overlap <GiB> <alloc|reg> [fill threads]   the pinning on a helper thread while this thread runs a
//                                                           loader-like loop (a kernel + event per 4 MiB, 2 ms apart)
//        lab_pin pageable <GiB> [fill threads]              plain mmap, no pinning: only with pageable memory access
// Every mode except overlap then measures the GPU's random 128-byte row gathers and a streaming read of the memory.
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

#include "lab/common/lab.h"

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point a) { return std::chrono::duration<double, std::milli>(Clock::now() - a).count(); }
constexpr double kGiB = 1073741824.0;

struct Mem {
    void* host = nullptr;
    void* dev = nullptr;
    size_t bytes = 0;
};

// Writes one byte per 4 KiB page (the kernel zeroes the page on the fault) on `threads` threads.
void touch(uint8_t* p, size_t bytes, int threads) {
    std::vector<std::thread> t;
    const size_t per = (bytes / threads + 4095) & ~size_t(4095);
    for (int i = 0; i < threads; ++i)
        t.emplace_back([=] {
            const size_t a = std::min(bytes, per * i), b = std::min(bytes, per * (i + 1));
            for (size_t o = a; o < b; o += 4096) p[o] = 1;
        });
    for (auto& x : t) x.join();
}

// cudaHostAlloc of `bytes` in `pieces` allocations on `threads` threads (the pieces are not contiguous: this only
// measures whether parallel calls pin faster).
std::vector<Mem> do_alloc(size_t bytes, int pieces, int threads) {
    std::vector<Mem> m(pieces);
    const size_t per = (bytes / pieces + 4095) & ~size_t(4095);
    std::atomic<int> next{0};
    std::vector<std::thread> t;
    const auto t0 = Clock::now();
    for (int i = 0; i < threads; ++i)
        t.emplace_back([&] {
            for (int k; (k = next++) < pieces;) {
                m[k].bytes = per;
                CK(cudaHostAlloc(&m[k].host, per, cudaHostAllocMapped | cudaHostAllocPortable));
                CK(cudaHostGetDevicePointer(&m[k].dev, m[k].host, 0));
            }
        });
    for (auto& x : t) x.join();
    const double ms = ms_since(t0);
    std::printf("RESULT %-44s | %.2f GiB | %8.0f ms | %.2f GiB/s\n",
                (std::string("cudaHostAlloc ") + std::to_string(pieces) + " pieces " + std::to_string(threads) + " thr").c_str(),
                bytes / kGiB, ms, bytes / kGiB / (ms / 1000));
    return m;
}

Mem do_map(size_t bytes, int fill_threads, bool huge) {
    Mem m;
    m.bytes = bytes;
    const auto t0 = Clock::now();
    m.host = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m.host == MAP_FAILED) {
        std::printf("mmap failed\n");
        std::exit(1);
    }
    if (huge && madvise(m.host, bytes, MADV_HUGEPAGE)) std::printf("madvise(MADV_HUGEPAGE) failed\n");
    touch(static_cast<uint8_t*>(m.host), bytes, fill_threads);
    const double ms = ms_since(t0);
    std::printf("RESULT %-44s | %.2f GiB | %8.0f ms | %.2f GiB/s\n",
                (std::string("mmap+touch ") + std::to_string(fill_threads) + " thr" + (huge ? " huge" : "")).c_str(),
                bytes / kGiB, ms, bytes / kGiB / (ms / 1000));
    return m;
}

void do_register(Mem& m, int pieces, int threads) {
    const size_t per = ((m.bytes / pieces) + (2u << 20) - 1) & ~size_t((2u << 20) - 1);
    std::atomic<int> next{0};
    std::vector<std::thread> t;
    const auto t0 = Clock::now();
    for (int i = 0; i < threads; ++i)
        t.emplace_back([&] {
            for (int k; (k = next++) < pieces;) {
                const size_t a = std::min(m.bytes, per * k), b = std::min(m.bytes, per * (k + 1));
                if (b > a) CK(cudaHostRegister(static_cast<uint8_t*>(m.host) + a, b - a, cudaHostRegisterMapped | cudaHostRegisterPortable));
            }
        });
    for (auto& x : t) x.join();
    const double ms = ms_since(t0);
    CK(cudaHostGetDevicePointer(&m.dev, m.host, 0));
    std::printf("RESULT %-44s | %.2f GiB | %8.0f ms | %.2f GiB/s   (device pointer %s host pointer)\n",
                (std::string("cudaHostRegister ") + std::to_string(pieces) + " pieces " + std::to_string(threads) + " thr").c_str(),
                m.bytes / kGiB, ms, m.bytes / kGiB / (ms / 1000), m.dev == m.host ? "==" : "!=");
    if (pieces > 1) {   // every piece's device pointer must continue the first one's
        for (int k = 1; k < pieces; ++k) {
            void* d = nullptr;
            uint8_t* h = static_cast<uint8_t*>(m.host) + per * k;
            if (per * k >= m.bytes) break;
            CK(cudaHostGetDevicePointer(&d, h, 0));
            if (d != static_cast<uint8_t*>(m.dev) + per * k) {
                std::printf("piece %d: device pointer not contiguous\n", k);
                std::exit(1);
            }
        }
    }
}

__global__ void gather_kernel(const uint4* __restrict__ table, const unsigned* __restrict__ idx, unsigned off, unsigned nidx,
                              int rows, uint4* __restrict__ out) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = t >> 3, lane = t & 7;
    if (row < rows) out[(size_t)row * 8 + lane] = table[(size_t)idx[(off + row) % nidx] * 8 + lane];
}
__global__ void write_kernel(uint4* p, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        p[i] = make_uint4((unsigned)i, 1, 2, 3);
}

// GPU reads of the memory: random 128-byte rows (16 per token, as the n-gram table's), and a streaming read.
void measure(const Mem& m) {
    unsigned* scratch = nullptr;
    CK(cudaMalloc(&scratch, 64));
    write_kernel<<<768, 256>>>(static_cast<uint4*>(m.dev), m.bytes / 16);   // as the loader's kernels write it
    CK(cudaDeviceSynchronize());
    const unsigned nrows = (unsigned)std::min<size_t>(m.bytes / 128, 0xFFFFFFFFu);
    const unsigned nidx = 13u << 20;
    std::vector<unsigned> idx(nidx);
    uint64_t st = 0x1234567ull;
    for (auto& v : idx) {
        st += 0x9E3779B97F4A7C15ull;
        uint64_t z = st;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        v = (unsigned)((z ^ (z >> 31)) % nrows);
    }
    unsigned* didx = nullptr;
    uint4* dout = nullptr;
    CK(cudaMalloc(&didx, (size_t)nidx * 4));
    CK(cudaMalloc(&dout, (size_t)1024 * 16 * 128));
    CK(cudaMemcpy(didx, idx.data(), (size_t)nidx * 4, cudaMemcpyHostToDevice));
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    unsigned window = 0;
    for (int tokens : {1, 16, 1024}) {
        const int rows = tokens * 16, threads = 256, blocks = (rows * 8 + threads - 1) / threads;
        const int launches = 200;
        lab::Timing t = lab::time_gpu(
            [&] {
                for (int l = 0; l < launches; ++l) {
                    gather_kernel<<<blocks, threads, 0, s>>>(static_cast<const uint4*>(m.dev), didx, window, nidx, rows, dout);
                    window += rows;
                }
            },
            5, s);
        std::printf("RESULT gather %4d tokens x 16 rows of 128 B          | %8.2f us a launch | %7.2f GB/s of rows\n", tokens,
                    t.median_ms * 1000 / launches, (double)rows * 128 * launches / (t.median_ms / 1000) / 1e9);
    }
    const size_t stream_bytes = std::min<size_t>(m.bytes, 4ull << 30);
    lab::Timing t = lab::time_gpu([&] { lab::raw_read_kernel<<<48 * 16, 512, 0, s>>>((const uint4*)m.dev, stream_bytes / 16, scratch); }, 5, s);
    lab::report("streaming read of the memory", (double)stream_bytes, t);
    void* d = nullptr;
    CK(cudaMalloc(&d, 1ull << 30));
    lab::raw_read(d, 1ull << 30, scratch, 5);
    CK(cudaFree(d));
}

// The loader's loop while it reads: a small kernel and an event per block, about 2 ms apart (13 GB/s, 4 MiB blocks).
// Prints how long the loop's CUDA calls were held up while the pinning ran on the helper thread.
void overlap(size_t bytes, bool reg, int fill_threads) {
    unsigned* d = nullptr;
    CK(cudaMalloc(&d, 64u << 20));
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cudaEvent_t e;
    CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    std::atomic<bool> done{false};
    double pin_ms = 0;
    Mem m;
    std::vector<Mem> pieces;
    const auto t0 = Clock::now();
    std::thread helper([&] {
        const auto a = Clock::now();
        if (reg) {
            m = do_map(bytes, fill_threads, false);
            do_register(m, 1, 1);
        } else {
            pieces = do_alloc(bytes, 1, 1);
        }
        pin_ms = ms_since(a);
        done = true;
    });
    int blocks = 0;
    double worst = 0, sum = 0;
    while (!done) {
        const auto a = Clock::now();
        write_kernel<<<96, 256, 0, s>>>(reinterpret_cast<uint4*>(d), (4u << 20) / 16);
        CK(cudaEventRecord(e, s));
        CK(cudaEventSynchronize(e));
        const double ms = ms_since(a);
        worst = std::max(worst, ms);
        sum += ms;
        ++blocks;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    helper.join();
    std::printf("RESULT %-44s | pin %8.0f ms | loop: %d blocks, kernel+wait mean %.3f ms, worst %.1f ms; wall %.0f ms\n",
                reg ? "overlap: mmap+register on a helper" : "overlap: cudaHostAlloc on a helper", pin_ms, blocks,
                sum / std::max(blocks, 1), worst, ms_since(t0));
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: lab_pin alloc|reg|overlap|pageable <GiB> [...]\n");
        return 2;
    }
    const std::string mode = argv[1];
    const size_t bytes = (size_t)(std::atof(argv[2]) * kGiB) & ~size_t((2u << 20) - 1);
    auto arg = [&](int i, int def) { return argc > i ? std::atoi(argv[i]) : def; };
    const auto t_ctx = Clock::now();
    CK(cudaFree(nullptr));
    int pageable = 0, use_host_ptr = 0, integrated = 0;
    CK(cudaDeviceGetAttribute(&pageable, cudaDevAttrPageableMemoryAccess, 0));
    CK(cudaDeviceGetAttribute(&use_host_ptr, cudaDevAttrCanUseHostPointerForRegisteredMem, 0));
    CK(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, 0));
    std::printf("context %.0f ms; integrated %d, pageable memory access %d, host pointer for registered memory %d; %u cpus\n",
                ms_since(t_ctx), integrated, pageable, use_host_ptr, std::thread::hardware_concurrency());
    if (mode == "alloc") {
        auto m = do_alloc(bytes, arg(3, 1), arg(4, 1));
        if (m.size() == 1) measure(m[0]);
        const auto t0 = Clock::now();
        for (auto& x : m) CK(cudaFreeHost(x.host));
        std::printf("free %.0f ms\n", ms_since(t0));
    } else if (mode == "reg") {
        Mem m = do_map(bytes, arg(3, 1), arg(4, 0) != 0);
        do_register(m, arg(5, 1), arg(6, 1));
        measure(m);
    } else if (mode == "overlap") {
        overlap(bytes, argc > 3 && std::string(argv[3]) == "reg", arg(4, 1));
    } else if (mode == "pageable") {
        if (!pageable) {
            std::printf("no pageable memory access on this GPU/OS: skipped\n");
            return 0;
        }
        Mem m = do_map(bytes, arg(3, 1), true);
        m.dev = m.host;
        measure(m);
    } else {
        std::printf("unknown mode %s\n", mode.c_str());
        return 2;
    }
    return 0;
}
