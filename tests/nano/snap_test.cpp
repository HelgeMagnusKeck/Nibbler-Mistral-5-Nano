// snap_test.cpp - nano_snap_test: Forward::run_snap (snapshots inside a prompt chunk, levers 68 and 69) and copy_rows /
// copy_snap (lever 69) on a model slice with an attention layer (blocks 0-3, block 3 the first with attention, and the
// head), chunks of 8, a picture row (media_rows) inside the first chunk. Every piece is read as the engine reads
// prompts, through run_snap (every row in the prompt form, also a single one). For each set of cut points:
//   - the run's logits are those of a plain run() of the same ids (the chunks and their bits are run()'s)
//   - each snapshot's bytes (the 32 GDP states, with MTP the trunk's h) are those of a snapshot() between two run()
//     calls cut there, and the second call's logits the plain run's
//   - a restore from it in the slot, and a copy into another slot over another conversation's entries (copy_rows of
//     the rows below it, copy_snap, restore), followed by the rest of the prompt: the plain run's logits and, with
//     MTP, its drafts (the head's cache below the snapshot and its h came along)
// The cuts: 1, 7, 8 (a chunk boundary), 9, n - 2, two inside one chunk, three over three chunks (one on a boundary),
// two inside the last chunk with a last piece of one row; and 3 inside one chunk, which run_snap refuses before
// anything runs (the slot's position and entries as they were). Also the plain run in pieces with three
// of one row (0, 8 and 29): the plain run's logits, so a one-row prompt piece has the bits of that row inside a
// longer chunk (with the prompt-row options run() would read it as a decode step, with other bits).
// The plain run is also run again, in another slot, and with prompt_t4x2 with qfuse switched: the same logits (a check
// that found the prompt chunks' shared expert reading stale rows under prompt_t4x2 and qfuse; forward.cpp, 2026-12-23).
// --locate 1 (diagnostics): the first sublayer whose streams differ between the plain run and run(n - 2) + run(rest).
// Run: pwsh -File tools\gpu.ps1 -TimeoutSec 120 build\i8sys\bin\nano_snap_test.exe [--models dir] [--mtp 1]
//      [--trunk8 1] [--router8 1] [--prompt-a8 1|2] [--prompt-moe4 1] [--kv8 1] [--prompt-dsa8 1] [--moe-sparse 1] [--trunk4 63] [--prompt-t4x2 1]
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <string>
#include <vector>

#include "src/gpu/gpu.h"
#include "src/gpu/stream.h"
#include "src/kern/gdp/gdp.h"
#include "src/nano/dims.h"
#include "src/nano/forward.h"
#include "src/nano/weights.h"

namespace {

using namespace fp4;

int failures = 0, checks = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) ++failures;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

// A Forward call that must work; prints and returns false otherwise.
bool ok(const Result<void>& r, const char* what) {
    if (r) return true;
    std::printf("FAIL %s: %s\n", what, r.error().message.c_str());
    ++failures;
    return false;
}

std::vector<float> logits_host(const nano::Forward& F) {
    std::vector<float> v(static_cast<size_t>(F.logit_rows()) * nano::kVocab);
    cudaMemcpy(v.data(), F.logits(), v.size() * 4, cudaMemcpyDeviceToHost);
    return v;
}

// the logits rows of the last run equal the plain run's last rows (a rest of one row keeps one)
bool same_rows(const nano::Forward& F, const std::vector<float>& plain) {
    const std::vector<float> got = logits_host(F);
    return !got.empty() && got.size() <= plain.size() && std::memcmp(got.data(), plain.data() + (plain.size() - got.size()), got.size() * 4) == 0;
}

std::vector<uint8_t> snap_host(const nano::Forward& F, int slot, int k, size_t bytes) {
    std::vector<uint8_t> v(bytes);
    cudaMemcpy(v.data(), F.snap_data(slot, k), bytes, cudaMemcpyDeviceToHost);
    return v;
}

int run(int argc, char** argv) {
#ifdef _WIN32
    std::string models = "D:\\Models\\Mistral-5-Nano-95B-A7B-Preview";
#else   // the same folder as WSL sees it
    std::string models = "/mnt/d/Models/Mistral-5-Nano-95B-A7B-Preview";
#endif
    int mtp = 0, trunk8 = 0, router8 = 0, prompt_a8 = 0, moe4 = 0, kv8 = 0, dsa8 = 0, moe_sparse = 0, trunk4 = 0, t4x2 = 0, locate = 0, qfuse = 1;
    for (int i = 1; i + 1 < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--models") models = argv[++i];
        else if (a == "--mtp") mtp = std::atoi(argv[++i]);
        else if (a == "--trunk8") trunk8 = std::atoi(argv[++i]);
        else if (a == "--router8") router8 = std::atoi(argv[++i]);   // with --trunk8 1
        else if (a == "--prompt-a8") prompt_a8 = std::atoi(argv[++i]);
        else if (a == "--prompt-moe4") moe4 = std::atoi(argv[++i]);
        else if (a == "--kv8") kv8 = std::atoi(argv[++i]);
        else if (a == "--prompt-dsa8") dsa8 = std::atoi(argv[++i]);
        else if (a == "--moe-sparse") moe_sparse = std::atoi(argv[++i]);
        else if (a == "--trunk4") trunk4 = std::atoi(argv[++i]);
        else if (a == "--prompt-t4x2") t4x2 = std::atoi(argv[++i]);
        else if (a == "--locate") locate = std::atoi(argv[++i]);
        else if (a == "--qfuse") qfuse = std::atoi(argv[++i]);
    }
    constexpr int kChunk = 8, kN = 30, kPicture = 5, kRows = 2;   // logits of the last kRows rows
    auto dev = gpu::start();
    if (!dev) return std::printf("FAIL %s\n", dev.error().message.c_str()), 1;
    nano::PlanOptions po;
    po.end_block = 4, po.head = 1, po.mtp = mtp > 0, po.trunk8 = trunk8 != 0, po.router8 = router8 != 0, po.trunk4 = static_cast<unsigned>(trunk4);
    po.moe_sparse = moe_sparse != 0;
    auto plan = nano::make_plan(models, po);
    if (!plan) return std::printf("FAIL %s\n", plan.error().message.c_str()), 1;
    nano::ForwardOptions fo;
    fo.max_chunk = kChunk, fo.max_logit_rows = 3, fo.max_context = 256, fo.slots = 3, fo.snapshots = 3, fo.mtp = mtp;
    fo.prompt_a8 = trunk8 ? prompt_a8 : 0, fo.prompt_moe4 = moe4 != 0, fo.prompt_t4x2 = trunk4 != 0 && t4x2 != 0;
    fo.kv8 = kv8 != 0, fo.prompt_dsa8 = dsa8 != 0, fo.moe_sparse = moe_sparse != 0;
    auto arena = gpu::Arena::create(plan->device_bytes() + nano::Forward::device_bytes(fo));
    if (!arena) return std::printf("FAIL %s\n", arena.error().message.c_str()), 1;
    auto stream = gpu::Stream::create();
    if (!stream) return std::printf("FAIL %s\n", stream.error().message.c_str()), 1;
    auto wr = nano::load(std::move(*plan), **arena, stream->get());
    if (!wr) return std::printf("FAIL load: %s\n", wr.error().message.c_str()), 1;
    auto fr = nano::Forward::create(**wr, **arena, fo, stream->get());
    if (!fr) return std::printf("FAIL %s\n", fr.error().message.c_str()), 1;
    nano::Forward& F = **fr;
    F.qfuse = qfuse != 0;
    const size_t snap_bytes = static_cast<size_t>(nano::kGdpLayers) * gdp::kStateBytes + (mtp > 0 ? static_cast<size_t>(nano::kDim) * 2 : 0);
    std::printf("blocks 0-3 and the head; chunks of %d, a prompt of %d ids with a picture row at %d; mtp %d, trunk8 %d, prompt_a8 %d, prompt_moe4 %d, "
                "kv8 %d, prompt_dsa8 %d, moe_sparse %d, trunk4 %d, prompt_t4x2 %d; snapshots compared over %zu bytes\n",
                kChunk, kN, kPicture, mtp, trunk8, fo.prompt_a8, moe4, kv8, dsa8, moe_sparse, trunk4, fo.prompt_t4x2, snap_bytes);

    // the prompt: <s>, then ids of ordinary text, a picture row (its key at or above kVocab, its embedding row given)
    std::vector<int32_t> ids = {1}, other = {1};
    for (int k = 1; k < kN; ++k) ids.push_back(1000 + (k * 7919) % 60000), other.push_back(3000 + (k * 104729) % 50000);
    ids[kPicture] = nano::kVocab + 7;
    std::vector<uint16_t> pic(nano::kDim);
    for (int k = 0; k < nano::kDim; ++k) {   // a bf16 row of the embedding's magnitude
        const float f = 0.02f * std::sin(0.37f * static_cast<float>(k));
        uint32_t u;
        std::memcpy(&u, &f, 4);
        pic[static_cast<size_t>(k)] = static_cast<uint16_t>(u >> 16);
    }
    uint16_t* pic_dev = nullptr;
    if (cudaMalloc(&pic_dev, pic.size() * 2) != cudaSuccess || cudaMemcpy(pic_dev, pic.data(), pic.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess)
        return std::printf("FAIL picture row\n"), 1;
    std::vector<const uint16_t*> rows(static_cast<size_t>(kN), nullptr);
    rows[kPicture] = pic_dev;
    const std::span<const int32_t> all(ids);
    // ids [b, e) with their picture rows, as the engine reads a prompt piece
    auto feed = [&](int slot, int b, int e, int logit_rows) {
        F.media_rows = rows.data() + b;
        auto r = F.run_snap(slot, all.subspan(static_cast<size_t>(b), static_cast<size_t>(e - b)), logit_rows, {});
        F.media_rows = nullptr;
        return r;
    };
    // drafts after the slot's last run (its last row's argmax as the next token)
    auto drafts = [&](int slot, std::vector<int32_t>& out) -> bool {
        std::vector<int32_t> am(static_cast<size_t>(F.logit_rows()));
        if (!ok(F.argmax(am), "argmax")) return false;
        out.assign(static_cast<size_t>(mtp), 0);
        const int32_t next = am.back();
        return ok(F.draft(std::span<const int>(&slot, 1), std::span<const int32_t>(&next, 1), mtp, out), "draft");
    };

    // the plain run: slot 2
    if (!ok(F.reset(2), "reset") || !ok(feed(2, 0, kN, kRows), "plain run")) return 1;
    const std::vector<float> plain = logits_host(F);
    std::vector<int32_t> plain_drafts;
    if (mtp > 0 && !drafts(2, plain_drafts)) return 1;
    // the same run again, in slot 2 and in slot 0: the same logits (every row has the bits it has alone)
    if (!ok(F.reset(2), "reset") || !ok(feed(2, 0, kN, kRows), "plain run")) return 1;
    check(logits_host(F) == plain, "the plain run again: the same logits");
    if (!ok(F.reset(0), "reset") || !ok(feed(0, 0, kN, kRows), "plain run")) return 1;
    check(logits_host(F) == plain, "the plain run in another slot: the same logits");
    if (fo.prompt_t4x2) {   // qfuse (lever 29): the reads' own A4 rows give the bits of lin()'s quantization pass
        F.qfuse = !F.qfuse;
        if (!ok(F.reset(2), "reset") || !ok(feed(2, 0, kN, kRows), "plain run")) return 1;
        check(logits_host(F) == plain, std::format("the plain run with qfuse {}: the same logits", F.qfuse ? "on" : "off"));
        F.qfuse = !F.qfuse;
    }
    {   // pieces of one row in the prompt form: rows 0, 8 and 29 alone
        if (!ok(F.reset(1), "reset")) return 1;
        const int cuts[] = {0, 1, kChunk, kChunk + 1, kN - 1, kN};
        for (int c = 0; c + 1 < 6; ++c)
            if (!ok(feed(1, cuts[c], cuts[c + 1], cuts[c + 1] == kN ? kRows : 0), "piece")) return 1;
        check(same_rows(F, plain), "the plain run in pieces with rows 0, 8 and 29 alone: the plain run's logits");
        std::vector<int32_t> d;
        if (mtp > 0) {
            if (!drafts(1, d)) return 1;
            check(d == plain_drafts, std::format("pieces with rows 0, 8 and 29 alone: the plain run's {} drafts", d.size()));
        }
    }

    if (locate) {   // diagnostics: the first sublayer where rows 28, 29 differ between the plain run and run(28) + run(rest)
        std::vector<std::vector<uint16_t>> got[2];
        int cur = 0;
        F.probe.streams = [&](int sub, int p0, int n, const uint16_t* R) {
            std::vector<uint16_t> h(static_cast<size_t>(n) * 3 * nano::kDim);
            cudaMemcpy(h.data(), R, h.size() * 2, cudaMemcpyDeviceToHost);
            if (p0 + n != kN) return;
            std::vector<uint16_t> last(h.end() - 2 * 3 * nano::kDim, h.end());
            got[cur].push_back(std::move(last));
            (void)sub;
        };
        std::vector<uint16_t> hid[2];
        F.probe.hidden = [&](int p0, int n, const uint16_t* h) {
            std::vector<uint16_t> v(static_cast<size_t>(n) * nano::kDim);
            cudaMemcpy(v.data(), h, v.size() * 2, cudaMemcpyDeviceToHost);
            if (p0 + n == kN) hid[cur].assign(v.end() - 2 * nano::kDim, v.end());
        };
        std::vector<float> lg[2];
        if (!ok(F.reset(2), "reset") || !ok(feed(2, 0, kN, kRows), "plain run")) return 1;
        lg[0] = logits_host(F);
        cur = 1;
        if (!ok(F.reset(1), "reset") || !ok(feed(1, 0, kN - 2, 0), "first part") || !ok(feed(1, kN - 2, kN, kRows), "rest")) return 1;
        lg[1] = logits_host(F);
        F.probe.streams = nullptr, F.probe.hidden = nullptr;
        std::printf("locate: %zu / %zu stream records; h after the final read %s; logits %s\n", got[0].size(), got[1].size(),
                    hid[0] == hid[1] ? "same" : "DIFFER", lg[0] == lg[1] ? "same" : "DIFFER");
        for (size_t x = 0; x < std::min(got[0].size(), got[1].size()); ++x)
            std::printf("locate: sublayer %d: rows 28, 29 %s\n", static_cast<int>(x) - 1, got[0][x] == got[1][x] ? "same" : "DIFFER");
        return 0;
    }
    struct Set {
        const char* what;
        std::vector<nano::Forward::SnapAt> at;
    };
    const Set sets[] = {
        {"row 1", {{0, 1}}},
        {"row 7 (the picture row inside the first piece)", {{1, kChunk - 1}}},
        {"row 8 (a chunk boundary)", {{2, kChunk}}},
        {"row 9", {{0, kChunk + 1}}},
        {"n - 2", {{1, kN - 2}}},
        {"two inside one chunk (9, 14)", {{0, kChunk + 1}, {2, kChunk + 6}}},
        {"three over three chunks (3, 8 on a boundary, 18)", {{1, 3}, {0, kChunk}, {2, 2 * kChunk + 2}}},
        {"two inside the last chunk, the last piece one row (25, 29)", {{2, 3 * kChunk + 1}, {0, kN - 1}}},
    };
    for (const Set& set : sets) {
        if (!ok(F.reset(0), "reset")) return 1;
        F.media_rows = rows.data();
        const auto r = F.run_snap(0, all, kRows, set.at);
        F.media_rows = nullptr;
        if (!ok(r, set.what)) return 1;
        check(logits_host(F) == plain, std::format("{}: the logits of a plain run", set.what));
        for (const auto& [k, at] : set.at) {
            check(F.snap_pos(0, k) == at, std::format("{}: snapshot {} at {} (expected {})", set.what, k, F.snap_pos(0, k), at));
            const std::vector<uint8_t> got = snap_host(F, 0, k, snap_bytes);
            // run(at), snapshot(), run(rest) in slot 1
            if (!ok(F.reset(1), "reset") || !ok(feed(1, 0, at, 0), "first part") || !ok(F.snapshot(1, 0), "snapshot")) return 1;
            check(snap_host(F, 1, 0, snap_bytes) == got, std::format("{}: snapshot at {}: the bytes of a snapshot() between run({}) and the rest",
                                                                     set.what, at, at));
            if (!ok(feed(1, at, kN, kRows), "rest")) return 1;
            check(same_rows(F, plain), std::format("{}: run({}) + run(rest): the plain run's logits", set.what, at));
            // a restore in slot 0, the rest
            if (!ok(F.restore(0, k), "restore") || !ok(feed(0, at, kN, kRows), "rest after restore")) return 1;
            check(same_rows(F, plain), std::format("{}: restored at {}, the rest: the plain run's logits", set.what, at));
            std::vector<int32_t> d;
            if (mtp > 0) {
                if (!drafts(0, d)) return 1;
                check(d == plain_drafts, std::format("{}: restored at {}: the plain run's {} drafts", set.what, at, d.size()));
            }
            // copied into slot 2 over another conversation (its rows and snapshot 1), restored there, the rest
            if (!ok(F.reset(2), "reset") || !ok(F.run(2, other, 0), "other conversation") || !ok(F.snapshot(2, 1), "snapshot")) return 1;
            if (F.max_window() >= 2) {   // a windowed step left in slot 2, as a request that ended with an error leaves it
                const int two[] = {2};
                const int32_t win[] = {other[1], other[2]};
                if (!ok(F.step(two, win, 2), "windowed step")) return 1;
            }
            if (!ok(F.copy_rows(0, 2, at), "copy_rows over a windowed step") || !ok(F.copy_snap(0, k, 2, 1), "copy_snap")) return 1;
            check(F.snap_pos(2, 1) == at, std::format("{}: the copy's position {} (expected {})", set.what, F.snap_pos(2, 1), at));
            if (!ok(F.restore(2, 1), "restore of the copy") || !ok(feed(2, at, kN, kRows), "rest after the copy")) return 1;
            check(same_rows(F, plain), std::format("{}: copied at {} into another slot, the rest: the plain run's logits", set.what, at));
            if (mtp > 0) {
                if (!drafts(2, d)) return 1;
                check(d == plain_drafts, std::format("{}: copied at {}: the plain run's {} drafts", set.what, at, d.size()));
            }
        }
    }
    {   // three inside the second chunk: refused before anything runs (the slot's position stays 0, its entries as they were)
        if (!ok(F.reset(0), "reset")) return 1;
        const int before[] = {F.snap_pos(0, 0), F.snap_pos(0, 1), F.snap_pos(0, 2)};
        const nano::Forward::SnapAt three[] = {{0, kChunk + 1}, {1, kChunk + 2}, {2, kChunk + 3}};
        F.media_rows = rows.data();
        const auto r = F.run_snap(0, all, kRows, three);
        F.media_rows = nullptr;
        check(!r && F.pos(0) == 0 && F.snap_pos(0, 0) == before[0] && F.snap_pos(0, 1) == before[1] && F.snap_pos(0, 2) == before[2],
              std::format("three snapshots inside the second chunk: refused ({}) before anything ran (position {}), entries as they were ({} {} {})",
                          !r, F.pos(0), F.snap_pos(0, 0), F.snap_pos(0, 1), F.snap_pos(0, 2)));
    }
    cudaFree(pic_dev);
    std::printf("%s: %d checks, %d failed\n", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) { return run(argc, argv); }
