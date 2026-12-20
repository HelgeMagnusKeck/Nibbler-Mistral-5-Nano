// placement.cpp - design F2 / A9 closing test: after a full load of the main model and the drafter, every device
// buffer is inside the one device block, the block lies in the GPU share (Windows' Dedicated counter grew by its
// size), Windows RAM grew only by the mapped allocations, the mapped regions are pinned host memory, and the GPU
// reads the block at share speed. Prints the budget and the load time. Exit 0 = pass.
//
// usage: load_placement [--no-drafter] [--probe] [--buffers N] [--in-flight N] [--block MiB]
//   --probe: read speeds once a second for 6 s after the load; the others set the loader's read pipeline
#include <cstdlib>
#include <cstring>

#include "tests/load/common.h"

#ifndef _WIN32
#include "src/sys/linux.h"
#endif

using namespace fp4;
using test::kGiB;

int main(int argc, char** argv) {
    const auto t_start = test::Clock::now();
    load::LoadOptions options;
    bool probe = false;
    for (int i = 1; i < argc; ++i) {
        const bool more = i + 1 < argc;
        if (!std::strcmp(argv[i], "--no-drafter")) options.drafter_dir.clear();
        else if (!std::strcmp(argv[i], "--probe")) probe = true;
        else if (!std::strcmp(argv[i], "--buffers") && more) options.slots = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (!std::strcmp(argv[i], "--in-flight") && more) options.in_flight = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (!std::strcmp(argv[i], "--block") && more) options.block_bytes = static_cast<uint32_t>(std::atoi(argv[++i])) << 20;
    }
    std::printf("read pipeline: %u buffers of %u MiB, %u reads in flight\n", options.slots, options.block_bytes >> 20,
                options.in_flight);
    auto loaded = test::load_all(options);
    if (!loaded) return test::die(loaded.error());
    test::Checks ck;
    gpu::Arena& arena = *loaded->arena;
    const load::Weights& w = *loaded->weights;
    const load::LoadPlan& plan = w.plan();

    // 1. Sizes against the design's budget (section 5): text weights without the embedding 22,753,225,244 B,
    // drafter without the codebooks 536,037,888 B. Our regions add only alignment.
    uint64_t text_device = 0, drafter_device = 0;
    for (const auto& t : plan.main.tensors()) {
        const auto* r = w.find(t.name);
        if (r && r->where == load::Where::device) text_device += t.bytes;
    }
    for (const auto& t : plan.drafter.tensors()) {
        const auto* r = w.find_drafter(t.name);
        if (r && r->where == load::Where::device) drafter_device += t.bytes;
    }
    std::printf("\ntensor bytes on the device: text %llu (design 22753225244), drafter %llu (design 536037888)\n",
                (unsigned long long)text_device, (unsigned long long)drafter_device);
    ck.expect(text_device == 22753225244ull, "text device bytes %llu != 22753225244", (unsigned long long)text_device);
    if (!options.drafter_dir.empty())
        ck.expect(drafter_device == 536037888ull, "drafter device bytes %llu != 536037888", (unsigned long long)drafter_device);

    // 2. Every region where the design says: device regions inside the block, mapped regions pinned host memory.
    const auto* block = static_cast<const uint8_t*>(arena.device_base());
    for (const load::Region& r : plan.regions) {
        cudaPointerAttributes a{};
        const cudaError_t e = cudaPointerGetAttributes(&a, r.ptr);
        if (r.where == load::Where::device) {
            const auto* p = static_cast<const uint8_t*>(r.ptr);
            ck.expect(e == cudaSuccess && a.type == cudaMemoryTypeDevice && p >= block &&
                          p + r.bytes <= block + arena.device_used(),
                      "region '%s' is not inside the device block", r.tag.c_str());
        } else {
            ck.expect(e == cudaSuccess && a.type == cudaMemoryTypeHost && r.host != nullptr,
                      "region '%s' is not pinned mapped host memory", r.tag.c_str());
        }
    }
    ck.expect(arena.device_used() <= arena.device_capacity(), "device block overrun");

    // 3. Windows' counters.
    auto placement = arena.verify();
    if (!placement) return test::die(placement.error());
#ifdef _WIN32
    std::printf("\nbudget (arena):\n%s\nplacement (Windows counters, this process):\n%s", arena.budget().c_str(),
                placement->report.c_str());
#else
    std::printf("\nbudget (arena):\n%s\nplacement:\n%s", arena.budget().c_str(), placement->report.c_str());
#endif
    ck.expect(placement->ok, "placement check failed (see above)");

    // 4. Read speed: the block in the share reads at ~280 GB/s; spilled memory at 242-263 (lab/memory 1).
    auto dev_gbps = gpu::read_gbps(arena.device_base(), arena.device_used() & ~size_t{15}, loaded->stream.get(), 3);
    if (!dev_gbps) return test::die(dev_gbps.error());
    const load::Region& ngram = plan.regions[plan.ngram_region];
    auto host_gbps = gpu::read_gbps(ngram.ptr, ngram.bytes & ~size_t{15}, loaded->stream.get(), 1);
    if (!host_gbps) return test::die(host_gbps.error());
    std::printf("\nGPU read speed: device block %.1f GB/s (%.2f GiB), mapped n-gram table %.1f GB/s (%.2f GiB)\n", *dev_gbps,
                arena.device_used() / kGiB, *host_gbps, ngram.bytes / kGiB);
    // Informational only: right after a load (and after the previous run freed ~42 GiB, which Windows then zeroes)
    // this measured 240-277 GB/s, and 279-284 a few seconds later (--probe); spilled memory reads 242-263. The speed
    // cannot tell the two apart; the counters above can.
    if (*dev_gbps < 265.0)
        std::printf("  note: below the share's ~280 GB/s; run with --probe to watch it settle\n");
    if (probe) {
        // How the read speed develops after the load: 1 GiB at the start, middle and end of the block, every second.
        const auto* base = static_cast<const uint8_t*>(arena.device_base());
        const size_t used = arena.device_used() & ~size_t{4095};
        for (int i = 0; i < 6; ++i) {
            std::printf("  t=%4.1f s:", test::since(t_start));
            for (size_t off : {size_t{0}, used / 2, used - (size_t{1} << 30)}) {
                auto g = gpu::read_gbps(base + off, size_t{1} << 30, loaded->stream.get(), 5);
                std::printf(" %6.1f", g ? *g : -1.0);
            }
            auto all = gpu::read_gbps(base, used, loaded->stream.get(), 2);
            auto h = gpu::read_gbps(ngram.ptr, size_t{1} << 30, loaded->stream.get(), 5);
            std::printf("  | whole block %6.1f | mapped 1 GiB %6.1f GB/s\n", all ? *all : -1.0, h ? *h : -1.0);
#ifdef _WIN32
            Sleep(1000);
#else
            sys::sleep_ms(1000);
#endif
        }
    }

    auto now = gpu::process_memory();
    if (now)
        std::printf("this process now: dedicated %.3f GiB, shared %.3f GiB (at start %.3f / %.3f)\n", now->dedicated / kGiB,
                    now->shared / kGiB, loaded->at_start.dedicated / kGiB, loaded->at_start.shared / kGiB);
    std::printf("\n%d checks passed, %d failed; %.1f s until here (freeing the memory at exit follows)\n", ck.passed, ck.failed,
                test::since(t_start));
    std::printf("RESULT %s\n", ck.failed ? "FAIL" : "PASS");
    std::fflush(stdout);
    return ck.failed ? 1 : 0;
}
