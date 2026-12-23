// ctx_fit.h - the start's context fit (engine.cpp run, README "Context"): the memory a start may fill and the context
// it runs with when the one asked for does not fit. Host only and without state, so tests/nano/ctx_fit_test.cpp
// checks the rules with made-up figures on the CPU: unified memory (the DGX Spark) cannot be had on the laptop or in WSL.
#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>

namespace fp4::nano {

// The figures the fit starts from, as the GPU layer reports them (src/gpu/gpu.h, system_memory.h).
struct FitMemory {
    bool unified = false;            // gpu::device().unified_memory: Linux without /dev/dxg (the DGX Spark)
    uint64_t share = 0;              // gpu::device().share_bytes: the GPU share; Linux the memory cudaMalloc takes from
                                     // (unified: MemTotal)
    std::optional<uint64_t> used;    // gpu::adapter_dedicated_used(): every process's use of it now (unified:
                                     // MemTotal - MemAvailable); empty when it cannot be read
    uint64_t cuda_free = 0;          // cudaMemGetInfo's free figure (0 when the call failed)
    uint64_t pinned = 0;             // the pinned host memory the start takes after the fit (Plan::pinned_bytes)
};

// The free memory. Not unified (Windows, WSL): what CUDA can have within what the share has free, the limit the arena
// is held to; with a use at or above the share, cudaMemGetInfo's figure alone. Unified: share - used is MemAvailable,
// which counts the page cache as free because the kernel gives it back on demand. cudaMemGetInfo counts that cache as
// used, so it is left out there: with it the same command got a context of 524,288 on one start and 454,656 on the
// next (GitHub issue 8); the Qwen engine's plan counts MemAvailable too (src/engine/memplan.cpp). Only when the use
// cannot be read does cudaMemGetInfo's figure stand in, as it did before.
inline uint64_t fit_free(const FitMemory& m) {
    if (m.unified && m.used) return m.share > *m.used ? m.share - *m.used : 0;
    return std::min<uint64_t>(m.cuda_free, m.used && m.share > *m.used ? m.share - *m.used : m.share);
}

// Unified memory only, kept free beyond the reserve: what the fit does not count and what comes out of the same RAM
// there - the forward pass's and the sampler's mapped tables, the moe_sparse load's scratch beside the staging, CUDA
// graphs and modules, page tables, the server's heap as it grows, and the machine's other programs. Linux pins by
// faulting pages in and registering them, so running short means the OOM killer, not an error the start could report.
// Not measured on a Spark (none here). The Qwen plan keeps 1 GiB of headroom plus its graphs above a set KV pool, and
// its auto pool keeps a 6 GiB reserve (src/engine/memplan.h).
inline constexpr uint64_t kFitUnifiedKeep = 4ull << 30;

// What the weights, caches and work memory may take of `free`: less `reserve` (what the process takes beyond the
// arena once the fit has run, measured on Windows: README "Context") and, on unified memory, less the pinned host
// memory, which comes out of the same RAM there (the Qwen plan also takes it off the free memory first), and less
// kFitUnifiedKeep. Pinned memory is not in the share on Windows, and under WSL it comes out of the virtual machine's
// RAM, not the GPU's memory.
inline uint64_t fit_budget(const FitMemory& m, uint64_t free, uint64_t reserve) {
    const uint64_t off = reserve + (m.unified ? m.pinned + kFitUnifiedKeep : 0);
    return free > off ? free - off : 0;
}

inline constexpr int kFitStep = 4096;   // a shortened context is a multiple of this
inline constexpr int kFitMin = 8192;    // and at least this

// prompt_chunk 0 (auto, engine.cpp kChunkLong): whether the longer prompt chunks are taken, from need_long(ctx), what a
// start with them takes. They are where they fit with the context asked for, or with long_ctx when more is asked for:
// a larger context is then shortened with their work memory counted, which trades context for reading speed (8,192-row
// chunks read 9-10 % faster for about 0.8 GiB). Strict does not trade the context: they must fit with all of it, else
// the shorter chunks take the context asked for rather than a refusal.
template <class NeedLong>
bool fit_long_chunk(int asked, int long_ctx, bool strict, uint64_t budget, NeedLong&& need_long) {
    return need_long(strict ? asked : std::min(asked, long_ctx)) <= budget;
}

struct FitChoice {
    int context = 0;       // the context to start with
    int largest = 0;       // the largest context that fits: the one asked for when it does, else a multiple of
                           // kFitStep below it and at least kFitMin; 0 when none does
    bool refuse = false;   // stop the start with an error instead
};

// need(ctx): the bytes a start with that context takes of `budget`. A context that does not fit is shortened to the
// largest that does, or refused: always with `strict` (--ctx-strict: clients set up for a fixed length would otherwise
// send prompts the server cuts off), and on unified memory when not even kFitMin fits, because the arena's own test
// there leaves the pinned memory out (src/gpu/arena.cpp). Elsewhere a start where nothing fits goes on with the context
// asked for, as it always has: Arena::create tests the device block alone (not the load's staging or the reserve) and,
// when it refuses, names the GPU share to set.
template <class Need>
FitChoice fit_context(int asked, uint64_t budget, bool unified, bool strict, Need&& need) {
    if (need(asked) <= budget) return {asked, asked, false};
    int ctx = (asked - 1) / kFitStep * kFitStep;
    while (ctx >= kFitMin && need(ctx) > budget) ctx -= kFitStep;
    FitChoice c;
    c.largest = ctx >= kFitMin ? ctx : 0;
    c.context = c.largest > 0 ? c.largest : asked;
    c.refuse = strict || (c.largest == 0 && unified);
    return c;
}

// Windows, a refused start: the GPU share in GB that would hold it, for the NVIDIA app's setting - what is in use of
// the share now (share - free: the display, other programs, the image encoder) plus `need` (the start's bytes with the
// reserve), in steps of 8 GB and at least 32, as Arena::create rounds its advice.
inline int fit_share_gb(uint64_t share, uint64_t free, uint64_t need) {
    const uint64_t want = (share > free ? share - free : 0) + need;
    const uint64_t step = 8ull << 30;
    return std::max(32, static_cast<int>((want + step - 1) / step * 8));
}

}  // namespace fp4::nano
