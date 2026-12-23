// ctx_fit_test.cpp - nano_ctx_fit_test: the Nano engine's context fit (src/nano/ctx_fit.h) on the CPU with made-up
// figures: the free memory on Windows / WSL and on unified memory (the DGX Spark, which this machine never is),
// the pinned memory, the reserve and unified memory's keep, the choice of context with and without --ctx-strict
// (among them GitHub issue 8's start: 524,288 asked for, 454,656 given while MemAvailable held it), the long prompt
// chunks under --ctx-strict and the GPU share a refused Windows start names.
// Run: build\<name>\bin\nano_ctx_fit_test.exe (no GPU)
#include <cstdio>
#include <optional>
#include <string>

#include "src/nano/ctx_fit.h"

namespace {

using fp4::nano::FitChoice;
using fp4::nano::FitMemory;

constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kReserve = 512 * kMiB;   // engine.cpp kFitReserve

int failures = 0, checks = 0;

void expect(bool ok, const std::string& what) {
    ++checks;
    if (!ok) ++failures;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

std::string gib(uint64_t b) {
    char t[32];
    std::snprintf(t, sizeof t, "%.2f GiB", static_cast<double>(b) / kGiB);
    return t;
}

uint64_t gib_x100(int hundredths) { return static_cast<uint64_t>(hundredths) * kGiB / 100; }

FitMemory memory(bool unified, uint64_t share, std::optional<uint64_t> used, uint64_t cuda_free, uint64_t pinned = 0) {
    FitMemory m;
    m.unified = unified, m.share = share, m.used = used, m.cuda_free = cuda_free, m.pinned = pinned;
    return m;
}

// Issue 8's start (6 slots, kv8: 5,940 bytes per token and slot): the weights and staging 53.15 GiB, the snapshots
// 0.48 GiB; the work memory is not in the report, so 2.92 GiB is taken, which makes the rule give the report's
// 454,656 from its 72.23 GiB.
uint64_t issue8_need(int ctx) { return gib_x100(5655) + static_cast<uint64_t>(ctx) * 5940 * 6; }

void expect_choice(const char* what, const FitChoice& c, int context, int largest, bool refuse) {
    expect(c.context == context && c.largest == largest && c.refuse == refuse,
           std::string(what) + ": context " + std::to_string(c.context) + ", largest " + std::to_string(c.largest) + ", refuse " +
               (c.refuse ? "yes" : "no") + " (expected " + std::to_string(context) + ", " + std::to_string(largest) + ", " +
               (refuse ? "yes" : "no") + ")");
}

}  // namespace

int main() {
    using fp4::nano::fit_budget;
    using fp4::nano::fit_context;
    using fp4::nano::fit_free;
    using fp4::nano::fit_long_chunk;
    using fp4::nano::fit_share_gb;
    using fp4::nano::kFitUnifiedKeep;

    // 1. The free memory, not unified (Windows: a 64 GiB share; WSL alike): the smaller of cudaMemGetInfo's figure and
    //    the share's free part, as before issue 8
    expect(fit_free(memory(false, 64 * kGiB, 2 * kGiB, 70 * kGiB)) == 62 * kGiB, "Windows: the share's free part when CUDA sees more (lent RAM)");
    expect(fit_free(memory(false, 64 * kGiB, 2 * kGiB, 60 * kGiB)) == 60 * kGiB, "Windows: cudaMemGetInfo's figure when it is smaller");
    expect(fit_free(memory(false, 64 * kGiB, std::nullopt, 70 * kGiB)) == 64 * kGiB, "Windows: no use figure: the whole share at most");
    expect(fit_free(memory(false, 64 * kGiB, 64 * kGiB, 3 * kGiB)) == 3 * kGiB, "Windows: a use at the share: cudaMemGetInfo's figure");
    expect(fit_free(memory(false, 64 * kGiB, 2 * kGiB, 0)) == 0, "Windows: cudaMemGetInfo failed (0): nothing free");
    expect(fit_free(memory(false, 64 * kGiB, 2 * kGiB, 70 * kGiB, 5 * kGiB)) == 62 * kGiB, "Windows: pinned memory does not change the free figure");

    // 2. Unified (the DGX Spark: share = MemTotal, used = MemTotal - MemAvailable): MemAvailable, the page cache
    //    included, whatever cudaMemGetInfo says
    const uint64_t total = gib_x100(11970);
    const uint64_t avail = 112 * kGiB;
    expect(fit_free(memory(true, total, total - avail, gib_x100(7223))) == avail,
           "unified: MemAvailable (112 GiB), not cudaMemGetInfo's 72.23 GiB");
    expect(fit_free(memory(true, total, total - avail, 118 * kGiB)) == avail, "unified: MemAvailable also when cudaMemGetInfo says more");
    expect(fit_free(memory(true, total, std::nullopt, gib_x100(7223))) == gib_x100(7223),
           "unified: no use figure (meminfo unreadable): cudaMemGetInfo's figure stands in");
    expect(fit_free(memory(true, total, total, gib_x100(7223))) == 0, "unified: MemAvailable 0: nothing free (not the whole machine)");

    // 3. The budget: the reserve off, and on unified memory the pinned memory and the keep too (one pool)
    expect(kFitUnifiedKeep == 4 * kGiB, "unified memory keeps 4 GiB free beyond the reserve");
    expect(fit_budget(memory(false, 0, std::nullopt, 0, 2 * kGiB), 62 * kGiB, kReserve) == 62 * kGiB - kReserve,
           "Windows: the budget is the free memory less 0.5 GiB (no pinned memory, no keep)");
    expect(fit_budget(memory(true, 0, std::nullopt, 0, 2 * kGiB), 112 * kGiB, kReserve) == 106 * kGiB - kReserve,
           "unified: less the 2 GiB of pinned memory and the 4 GiB keep as well");
    expect(fit_budget(memory(true, 0, std::nullopt, 0, 0), 112 * kGiB, kReserve) == 108 * kGiB - kReserve,
           "unified, nothing pinned: the keep still");
    expect(fit_budget(memory(true, 0, std::nullopt, 0, 2 * kGiB), 6 * kGiB, kReserve) == 0,
           "unified: less free than pinned + keep + reserve: 0");
    expect(fit_budget(memory(true, 0, std::nullopt, 0, 2 * kGiB), 6 * kGiB + kReserve, kReserve) == 0,
           "unified: free exactly pinned + keep + reserve: 0");
    expect(fit_budget(memory(false, 0, std::nullopt, 0, 0), kReserve / 2, kReserve) == 0, "less free than the reserve: 0");

    // 4. The context (need(ctx) = fixed + ctx x bytes per token x slots)
    const auto need = [](int ctx) { return issue8_need(ctx); };
    const uint64_t b_cuda = fit_budget(memory(false, 0, std::nullopt, 0), gib_x100(7223), kReserve);
    expect_choice("issue 8, the old rule (72.23 GiB free): 524,288 shortened", fit_context(524288, b_cuda, false, false, need), 454656, 454656, false);
    const FitMemory spark = memory(true, total, total - avail, gib_x100(7223), gib_x100(160));
    const uint64_t b_spark = fit_budget(spark, fit_free(spark), kReserve);
    std::printf("     issue 8 on unified memory: budget %s (MemAvailable 112 GiB less 1.60 GiB pinned, 4.5 GiB kept free), "
                "need at 524,288: %s\n",
                gib(b_spark).c_str(), gib(need(524288)).c_str());
    expect(b_spark == avail - gib_x100(160) - kFitUnifiedKeep - kReserve, "issue 8, unified: budget = MemAvailable - pinned - 4.5 GiB");
    expect_choice("issue 8, MemAvailable: 524,288 as asked", fit_context(524288, b_spark, true, false, need), 524288, 524288, false);
    expect_choice("issue 8, MemAvailable and --ctx-strict: as asked", fit_context(524288, b_spark, true, true, need), 524288, 524288, false);
    expect_choice("--ctx-strict, 72.23 GiB free: refused, 454,656 named", fit_context(524288, b_cuda, false, true, need), 454656, 454656, true);
    expect_choice("--ctx-strict on unified memory: refused alike", fit_context(524288, b_cuda, true, true, need), 454656, 454656, true);
    const uint64_t b_exact = need(131072);
    expect_choice("exactly the budget: as asked", fit_context(131072, b_exact, false, false, need), 131072, 131072, false);
    expect_choice("one byte short: the next multiple of 4,096 below", fit_context(131072, b_exact - 1, false, false, need), 126976, 126976, false);
    expect_choice("100,000 asked, too much: the multiple of 4,096 below it", fit_context(100000, need(99999), false, false, need), 98304, 98304, false);
    // A unified machine where 524,288 would leave 2 GiB beside the pinned memory and the reserve: the keep shortens it
    // (2 GiB / 35,640 bytes per token = 60,255 tokens less: 464,033, the multiple of 4,096 below it 462,848)
    const FitMemory tight = memory(true, total, std::nullopt, 0, gib_x100(160));
    const uint64_t tight_free = need(524288) + gib_x100(160) + kReserve + 2 * kGiB;
    expect(need(524288) <= tight_free - gib_x100(160) - kReserve, "tight unified machine: 524,288 would fit without the keep");
    expect_choice("tight unified machine: the keep shortens 524,288", fit_context(524288, fit_budget(tight, tight_free, kReserve), true, false, need),
                  462848, 462848, false);

    // 5. Nothing of at least 8,192 fits: unified refuses (its arena test leaves the pinned memory out); elsewhere the
    //    start goes on with the context asked for and the arena gives the share to set; --ctx-strict refuses everywhere
    const uint64_t b_none = need(8192) - 1;
    expect_choice("nothing fits, Windows: the context asked for goes on to the arena", fit_context(131072, b_none, false, false, need), 131072, 0, false);
    expect_choice("nothing fits, Windows, --ctx-strict: refused", fit_context(131072, b_none, false, true, need), 131072, 0, true);
    expect_choice("nothing fits, unified: refused", fit_context(131072, b_none, true, false, need), 131072, 0, true);
    expect_choice("nothing fits, unified, --ctx-strict: refused", fit_context(131072, b_none, true, true, need), 131072, 0, true);
    expect_choice("8,192 asked, one byte short, unified: refused", fit_context(8192, b_none, true, false, need), 8192, 0, true);
    expect_choice("8,192 asked, one byte short, Windows, --ctx-strict: refused", fit_context(8192, b_none, false, true, need), 8192, 0, true);
    expect_choice("2,048 asked, too much, Windows: goes on", fit_context(2048, need(2048) - 1, false, false, need), 2048, 0, false);
    expect_choice("2,048 asked, too much, Windows, --ctx-strict: refused", fit_context(2048, need(2048) - 1, false, true, need), 2048, 0, true);
    expect_choice("2,048 asked, fits: as asked (no step of 4,096 forced)", fit_context(2048, need(2048), true, true, need), 2048, 2048, false);

    // 6. The long prompt chunks (prompt_chunk 0; here 800 MiB more work memory than the short ones). Without strict
    //    they are taken when they fit at min(asked, 131,072), and a larger context is fitted with them counted; strict
    //    takes them only where they fit with all of the context asked for, so the short ones keep it from a refusal.
    const uint64_t long_more = 800 * kMiB;
    int long_asked_at = 0;
    const auto need_long = [&](int ctx) {
        long_asked_at = ctx;
        return need(ctx) + long_more;
    };
    const auto need_long_fn = [&](int ctx) { return need(ctx) + long_more; };
    const uint64_t b_half = need(524288) + 400 * kMiB;   // 524,288 fits with the short chunks, not with the long ones
    bool taken = fit_long_chunk(524288, 131072, false, b_half, need_long);
    expect(taken && long_asked_at == 131072, "long chunks, 524,288 asked: tested at 131,072 and taken");
    expect_choice("  ... and the context fitted with them: 512,000",
                  fit_context(524288, b_half, false, false, need_long_fn), 512000, 512000, false);
    taken = fit_long_chunk(524288, 131072, true, b_half, need_long);
    expect(!taken && long_asked_at == 524288, "long chunks, --ctx-strict: tested at 524,288 and not taken");
    expect_choice("  ... so the short chunks start 524,288 as asked", fit_context(524288, b_half, false, true, need), 524288, 524288, false);
    expect_choice("  (with the long chunks counted it would have been refused)", fit_context(524288, b_half, false, true, need_long_fn),
                  512000, 512000, true);
    taken = fit_long_chunk(524288, 131072, true, need_long_fn(524288), need_long);
    expect(taken, "long chunks, --ctx-strict, room for them at 524,288: taken");
    taken = fit_long_chunk(65536, 131072, false, need_long_fn(65536), need_long);
    expect(taken && long_asked_at == 65536, "long chunks, 65,536 asked: tested at 65,536 and taken");
    taken = fit_long_chunk(65536, 131072, true, need_long_fn(65536) - 1, need_long);
    expect(!taken && long_asked_at == 65536, "long chunks, 65,536 asked, --ctx-strict, one byte short: not taken");
    taken = fit_long_chunk(131072, 131072, false, need_long_fn(131072) - 1, need_long);
    expect(!taken, "long chunks, no room at 131,072: not taken");

    // 7. The GPU share a refused Windows start names: what is in use of the share now plus the start's need, in steps
    //    of 8 GB, at least 32
    expect(fit_share_gb(64 * kGiB, gib_x100(6167), 70 * kGiB) == 80, "share: 64 GiB, 61.67 free, 70 GiB needed: 80 GB");
    expect(fit_share_gb(64 * kGiB, 62 * kGiB, 62 * kGiB) == 64, "share: exactly 64 GiB wanted: 64 GB");
    expect(fit_share_gb(64 * kGiB, 62 * kGiB, 62 * kGiB + 1) == 72, "share: a byte more: 72 GB");
    expect(fit_share_gb(32 * kGiB, 30 * kGiB, 10 * kGiB) == 32, "share: a small need: at least 32 GB");
    expect(fit_share_gb(64 * kGiB, 70 * kGiB, 70 * kGiB) == 72, "share: more free than the share (no use): the need alone");

    std::printf("%d of %d checks passed\n%s\n", checks - failures, checks, failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
