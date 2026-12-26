// pack_test.cpp - nano_pack_test: Forward::run_packed (lever 78, several slots' prompt pieces in one chunk) against
// run_snap of each piece alone. Four slots, each with a piece of its own: fresh prompts of 60 and 2 rows, a piece of
// 37 rows behind a prefix of 2,100 (positions past 2,048: the lightning indexer's selection) and one of 91 rows behind
// a prefix of 30 that keeps 2 logit rows; in-chunk snapshots (one at row 1, tails at n - 2) and keep_end. The pieces
// are read alone (run_snap), packed in one chunk in two orders, and in two packs (one of a single piece). For every
// slot in every arm: the logits rows, the snapshot entries' bytes and positions, end_head's logits, with MTP the drafts,
// then three greedy decode steps' logits (the slot's GDP state, KV and indexer caches, MTP rows as the read left
// them), then end_restore from the tail snapshot, end_head and the first step again. Every one must equal the alone
// arm's bits. Also: run_packed refuses duplicate slots and more rows than a chunk before anything runs.
// Run: pwsh -File tools\gpu.ps1 -TimeoutSec 300 build\l78\bin\nano_pack_test.exe [--models dir] [--blocks 4|40] [--mtp 1]
//      [--trunk8 1] [--router8 1] [--head8 1] [--prompt-a8 1|2] [--prompt-moe4 1] [--kv8 1] [--prompt-dsa8 1] [--moe-sparse 1] [--expert-s2 1]
//      [--trunk4 63] [--prompt-t4x2 1] [--long 0] [--big 1] [--prompt-gdpc R]
// --prompt-gdpc R: the GDP cores in chunks for sequences of R rows and more (forward.h prompt_gdpc, gdpc_rows; the engine's
// 513 needs more rows than these pieces have), e.g. 16: a packed core launch then mixes chunked and scanned sequences.
// --blocks 4: blocks 0-3 (block 3 the first with attention) and the head, a load of seconds; 40: the whole model.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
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
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

int failures = 0, checks = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) ++failures;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

bool ok(const Result<void>& r, const char* what) {
    if (r) return true;
    std::printf("FAIL %s: %s\n", what, r.error().message.c_str());
    ++failures;
    return false;
}

uint64_t digest(const void* p, size_t bytes) {   // FNV-1a over 64-bit words
    uint64_t h = 1469598103934665603ull;
    const auto* w = static_cast<const uint64_t*>(p);
    for (size_t i = 0; i < bytes / 8; ++i) h = (h ^ w[i]) * 1099511628211ull;
    return h;
}

int32_t argmax_row(const std::vector<float>& v, size_t row) {
    const float* r = v.data() + row * nano::kVocab;
    return static_cast<int32_t>(std::max_element(r, r + nano::kVocab) - r);
}

struct PieceSpec {
    int slot = 0, prefix = 0, n = 0, lr = 1;
    std::vector<nano::Forward::SnapAt> at;
    bool keep = false;
    int end_k = -1;   // the tail snapshot end_restore starts from (-1: none)
    std::vector<int32_t> ids;   // prefix, then the piece
};

// What one arm saw of one slot, in order: (label, digest).
using Record = std::vector<std::pair<std::string, uint64_t>>;

int run(int argc, char** argv) {
#ifdef _WIN32
    std::string models = "D:\\Models\\Mistral-5-Nano-95B-A7B-Preview";
#else   // the same folder as WSL sees it
    std::string models = "/mnt/d/Models/Mistral-5-Nano-95B-A7B-Preview";
#endif
    int blocks = 4, mtp = 0, prompt_a8 = 0, moe4 = 0, kv8 = 0, t4x2 = 0, lng = 1, big = 0, gdpc = 0, dsa8 = 0;
    nano::PlanOptions po;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        const int v = std::atoi(argv[i + 1]);
        if (a == "--models") models = argv[i + 1];
        else if (a == "--blocks") blocks = v;
        else if (a == "--mtp") mtp = v;
        else if (a == "--trunk8") po.trunk8 = v != 0;
        else if (a == "--router8") po.router8 = v != 0;   // with --trunk8 1
        else if (a == "--head8") po.head8 = v != 0;
        else if (a == "--prompt-a8") prompt_a8 = v;
        else if (a == "--prompt-moe4") moe4 = v;
        else if (a == "--kv8") kv8 = v;
        else if (a == "--prompt-dsa8") dsa8 = v;
        else if (a == "--moe-sparse") po.moe_sparse = v != 0;
        else if (a == "--expert-s2") po.expert_s2 = v != 0;
        else if (a == "--trunk4") po.trunk4 = static_cast<unsigned>(v);
        else if (a == "--prompt-t4x2") t4x2 = v;
        else if (a == "--long") lng = v;
        else if (a == "--big") big = v;
        else if (a == "--prompt-gdpc") gdpc = v;
        else return std::printf("FAIL unknown argument %s\n", a.c_str()), 1;
    }
    // kern/prod picks its kernel by the chunk's rows: up to 32 the row product, up to 64 32-row slices, then tiles, from
    // 1,024 rows other tile shapes (the TMA tiles under prompt_a8 2). The small pieces (2-91 rows, 190 packed) cross the
    // first three; --big 1 (700, 2, 450 and 300 rows: each under 1,024 alone, 1,452 packed) the last.
    constexpr int kSlots = 4, kSteps = 3;
    const int kChunk = big ? 2048 : 256;
    const int long_prefix = lng ? 2100 : 40;
    auto dev = gpu::start();
    if (!dev) return std::printf("FAIL %s\n", dev.error().message.c_str()), 1;
    po.end_block = std::clamp(blocks, 1, 40), po.head = 1, po.mtp = mtp > 0;
    po.expert_s2 = po.expert_s2 && po.moe_sparse;
    auto plan = nano::make_plan(models, po);
    if (!plan) return std::printf("FAIL %s\n", plan.error().message.c_str()), 1;
    nano::ForwardOptions fo;
    fo.max_chunk = kChunk, fo.max_logit_rows = 6, fo.max_context = big ? 4096 : 2560, fo.slots = kSlots, fo.snapshots = 3, fo.mtp = mtp;
    fo.prompt_a8 = po.trunk8 ? prompt_a8 : 0, fo.prompt_moe4 = moe4 != 0, fo.prompt_t4x2 = po.trunk4 != 0 && t4x2 != 0;
    fo.kv8 = kv8 != 0, fo.prompt_dsa8 = dsa8 != 0, fo.moe_sparse = po.moe_sparse, fo.keep_end = true, fo.prompt_gdpc = gdpc > 0;
    auto arena = gpu::Arena::create(plan->device_bytes() + nano::Forward::device_bytes(fo));
    if (!arena) return std::printf("FAIL %s\n", arena.error().message.c_str()), 1;
    auto stream = gpu::Stream::create();
    if (!stream) return std::printf("FAIL %s\n", stream.error().message.c_str()), 1;
    const auto t_load = Clock::now();
    auto wr = nano::load(std::move(*plan), **arena, stream->get());
    if (!wr) return std::printf("FAIL load: %s\n", wr.error().message.c_str()), 1;
    auto fr = nano::Forward::create(**wr, **arena, fo, stream->get());
    if (!fr) return std::printf("FAIL %s\n", fr.error().message.c_str()), 1;
    nano::Forward& F = **fr;
    if (gdpc > 0) F.gdpc_rows = std::max(gdpc, nano::Forward::kEndRows + 1);   // the last rows' replay is the scan
    const size_t snap_bytes = nano::Forward::snapshot_bytes(fo);
    std::printf("blocks 0-%d and the head (loaded in %.1f s); chunks of %d, %d slots; mtp %d, trunk8 %d, head8 %d, prompt_a8 %d, prompt_moe4 %d, "
                "kv8 %d, prompt_dsa8 %d, moe_sparse %d, expert_s2 %d, trunk4 %u, prompt_t4x2 %d, prompt_gdpc %d; prefix of the long piece %d\n",
                po.end_block - 1, ms_since(t_load) / 1e3, kChunk, kSlots, mtp, po.trunk8, po.head8, fo.prompt_a8, moe4, kv8, dsa8, po.moe_sparse,
                po.expert_s2, po.trunk4, fo.prompt_t4x2, gdpc, long_prefix);

    std::vector<PieceSpec> spec(kSlots);
    const int n0 = big ? 700 : 60, n2 = big ? 450 : 37, n3 = big ? 300 : 91;
    spec[0] = {0, 0, n0, 1, {{0, 20}, {1, n0 - 2}}, true, 1, {}};
    spec[1] = {1, 0, 2, 1, {}, true, -1, {}};
    spec[2] = {2, long_prefix, n2, 1, {{0, n2 - 2}}, true, 0, {}};
    spec[3] = {3, 30, n3, 2, {{2, 1}, {0, n3 - 2}}, false, -1, {}};
    for (int s = 0; s < kSlots; ++s) {   // ordinary text ids, <s> first, distinct per slot
        PieceSpec& p = spec[static_cast<size_t>(s)];
        p.ids.push_back(1);
        for (int k = 1; k < p.prefix + p.n; ++k) p.ids.push_back(1000 + (k * 7919 + s * 104729) % 60000);
    }
    auto piece_ids = [&](const PieceSpec& p) { return std::span<const int32_t>(p.ids).subspan(static_cast<size_t>(p.prefix)); };
    auto logits_host = [&]() {
        std::vector<float> v(static_cast<size_t>(F.logit_rows()) * nano::kVocab);
        cudaMemcpy(v.data(), F.logits(), v.size() * 4, cudaMemcpyDeviceToHost);
        return v;
    };
    // the slot's prefix, read alone in both arms
    auto prefix = [&](const PieceSpec& p) -> bool {
        if (!ok(F.reset(p.slot), "reset")) return false;
        return p.prefix == 0 || ok(F.run_snap(p.slot, std::span<const int32_t>(p.ids).first(static_cast<size_t>(p.prefix)), 0, {}), "prefix");
    };
    // right after the read: its logits rows (rows `row0` .. of the run's logits), the snapshot entries, end_head
    auto record_read = [&](const PieceSpec& p, const std::vector<float>& lg, int row0, Record& rec, std::vector<float>& last) -> bool {
        const size_t V = nano::kVocab;
        for (int r = 0; r < p.lr; ++r)
            rec.emplace_back(std::format("logits row {} of {}", r, p.lr), digest(lg.data() + (static_cast<size_t>(row0 + r)) * V, V * 4));
        last.assign(lg.begin() + static_cast<std::ptrdiff_t>((row0 + p.lr - 1) * V), lg.begin() + static_cast<std::ptrdiff_t>((row0 + p.lr) * V));
        for (const auto& a : p.at) {
            std::vector<uint8_t> b(snap_bytes);
            cudaMemcpy(b.data(), F.snap_data(p.slot, a.k), snap_bytes, cudaMemcpyDeviceToHost);
            rec.emplace_back(std::format("snapshot {} at {} (position {})", a.k, a.at, F.snap_pos(p.slot, a.k)), digest(b.data(), b.size()));
        }
        rec.emplace_back("position after the read", static_cast<uint64_t>(F.pos(p.slot)));
        if (p.keep) {
            rec.emplace_back(std::format("kept end at {}, rows at {}", F.end_at(p.slot), F.end_rows(p.slot)),
                             static_cast<uint64_t>(F.end_at(p.slot)) * 100000ull + static_cast<uint64_t>(F.end_rows(p.slot) + 1));
            if (!ok(F.end_head(p.slot), "end_head")) return false;
            const std::vector<float> e = logits_host();
            rec.emplace_back("end_head's logits", digest(e.data(), e.size() * 4));
        }
        return true;
    };
    // after it: drafts, decode steps, the kept end again
    auto record_after = [&](const PieceSpec& p, const std::vector<float>& last, Record& rec) -> bool {
        int32_t next = argmax_row(last, 0);
        const int slot = p.slot;
        if (mtp > 0) {
            std::vector<int32_t> d(static_cast<size_t>(mtp));
            if (!ok(F.draft(std::span<const int>(&slot, 1), std::span<const int32_t>(&next, 1), mtp, d), "draft")) return false;
            rec.emplace_back("drafts", digest(d.data(), d.size() * 4) ^ static_cast<uint64_t>(d[0]));
        }
        const int32_t first = next;
        uint64_t first_step = 0;
        for (int k = 0; k < kSteps; ++k) {
            if (!ok(F.step(std::span<const int>(&slot, 1), std::span<const int32_t>(&next, 1)), "step")) return false;
            const std::vector<float> lg = logits_host();
            const uint64_t h = digest(lg.data(), static_cast<size_t>(nano::kVocab) * 4);
            if (k == 0) first_step = h;
            rec.emplace_back(std::format("decode step {} (fed {})", k + 1, next), h);
            next = argmax_row(lg, 0);
        }
        if (p.end_k >= 0) {
            if (!ok(F.end_restore(slot, p.end_k), "end_restore") || !ok(F.end_head(slot), "end_head")) return false;
            const std::vector<float> e = logits_host();
            rec.emplace_back("end_head after end_restore", digest(e.data(), e.size() * 4));
            if (!ok(F.step(std::span<const int>(&slot, 1), std::span<const int32_t>(&first, 1)), "step after end_restore")) return false;
            const std::vector<float> lg = logits_host();
            const uint64_t h = digest(lg.data(), static_cast<size_t>(nano::kVocab) * 4);
            check(h == first_step, std::format("slot {}: the first step after end_restore has the first step's logits", slot));
            rec.emplace_back("first step after end_restore", h);
        }
        return true;
    };

    // the alone arm
    std::vector<Record> alone(kSlots);
    double alone_ms = 0;
    for (const PieceSpec& p : spec) {
        if (!prefix(p)) return 1;
        const auto t = Clock::now();
        if (!ok(F.run_snap(p.slot, piece_ids(p), p.lr, p.at, p.keep), "piece alone")) return 1;
        alone_ms += ms_since(t);
        std::vector<float> last;
        const std::vector<float> lg = logits_host();
        if (!record_read(p, lg, 0, alone[static_cast<size_t>(p.slot)], last) || !record_after(p, last, alone[static_cast<size_t>(p.slot)])) return 1;
    }
    std::printf("alone: %zu records per slot (%zu, %zu, %zu, %zu); the four pieces' runs %.1f ms in all\n", alone[0].size(), alone[0].size(),
                alone[1].size(), alone[2].size(), alone[3].size(), alone_ms);

    // a packed arm: every prefix, then the packs (indices into spec), then each slot's records
    auto packed = [&](const char* name, const std::vector<std::vector<int>>& packs) -> bool {
        for (const PieceSpec& p : spec)
            if (!prefix(p)) return false;
        std::vector<Record> got(kSlots);
        std::vector<std::vector<float>> last(kSlots);
        double ms = 0;
        for (const auto& pack : packs) {
            std::vector<nano::Forward::Piece> pieces;
            for (int x : pack) {
                const PieceSpec& p = spec[static_cast<size_t>(x)];
                pieces.push_back({p.slot, piece_ids(p), p.lr, p.at, p.keep});
            }
            const auto t = Clock::now();
            if (!ok(F.run_packed(pieces), name)) return false;
            ms += ms_since(t);
            check(F.logit_rows() == [&] { int a = 0; for (int x : pack) a += spec[static_cast<size_t>(x)].lr; return a; }(),
                  std::format("{}: {} logit rows", name, F.logit_rows()));
            const std::vector<float> lg = logits_host();
            int row = 0;
            for (int x : pack) {
                const PieceSpec& p = spec[static_cast<size_t>(x)];
                if (!record_read(p, lg, row, got[static_cast<size_t>(p.slot)], last[static_cast<size_t>(p.slot)])) return false;
                row += p.lr;
            }
        }
        for (const PieceSpec& p : spec)
            if (!record_after(p, last[static_cast<size_t>(p.slot)], got[static_cast<size_t>(p.slot)])) return false;
        std::printf("%s: packed runs %.1f ms in all\n", name, ms);
        for (int s = 0; s < kSlots; ++s) {
            const Record& a = alone[static_cast<size_t>(s)];
            const Record& b = got[static_cast<size_t>(s)];
            bool same = a.size() == b.size();
            std::string first;
            for (size_t k = 0; same && k < a.size(); ++k)
                if (a[k] != b[k]) same = false, first = std::format(" (first difference: {} / {})", a[k].first, b[k].first);
            if (same) {
                check(true, std::format("{}: slot {} ({} rows behind {}): all {} records equal alone's", name, s, spec[static_cast<size_t>(s)].n,
                                        spec[static_cast<size_t>(s)].prefix, a.size()));
            } else {
                check(false, std::format("{}: slot {}: {} records alone, {} packed{}", name, s, a.size(), b.size(), first));
                for (size_t k = 0; k < std::max(a.size(), b.size()); ++k)
                    std::printf("     %-50s %016llx %016llx\n", k < a.size() ? a[k].first.c_str() : (k < b.size() ? b[k].first.c_str() : ""),
                                k < a.size() ? static_cast<unsigned long long>(a[k].second) : 0ull,
                                k < b.size() ? static_cast<unsigned long long>(b[k].second) : 0ull);
            }
        }
        return true;
    };
    if (!packed("one pack, slots 0 1 2 3", {{0, 1, 2, 3}})) return 1;
    if (!packed("one pack, slots 3 2 1 0", {{3, 2, 1, 0}})) return 1;
    if (!packed("packs {2} and {3 0 1}", {{2}, {3, 0, 1}})) return 1;

    {   // refusals before anything runs
        for (const PieceSpec& p : spec)
            if (!prefix(p)) return 1;
        const nano::Forward::Piece dup[] = {{0, piece_ids(spec[0]), 1, {}, false}, {0, piece_ids(spec[1]), 1, {}, false}};
        const auto r1 = F.run_packed(dup);
        check(!r1 && F.pos(0) == 0, std::format("the same slot twice: refused ({}), position {}", !r1, F.pos(0)));
        std::vector<int32_t> many(static_cast<size_t>(kChunk), 1000);
        const nano::Forward::Piece over[] = {{0, std::span<const int32_t>(many), 1, {}, false}, {1, piece_ids(spec[1]), 1, {}, false}};
        const auto r2 = F.run_packed(over);
        check(!r2 && F.pos(0) == 0 && F.pos(1) == 0, std::format("{} rows in a chunk of {}: refused ({}), positions {} {}", kChunk + 2, kChunk, !r2,
                                                                 F.pos(0), F.pos(1)));
        const int sp = F.snap_pos(3, 0);
        const nano::Forward::SnapAt bad[] = {{0, 5}, {0, 7}};
        const nano::Forward::Piece badsnap[] = {{1, piece_ids(spec[1]), 1, {}, false}, {3, piece_ids(spec[3]), 1, bad, false}};
        const auto r3 = F.run_packed(badsnap);
        check(!r3 && F.pos(1) == 0 && F.pos(3) == 30 && F.snap_pos(3, 0) == sp,
              std::format("one entry twice in a piece: refused ({}), positions {} {}, entry at {} as before", !r3, F.pos(1), F.pos(3), F.snap_pos(3, 0)));
    }
    std::printf("%s: %d checks, %d failed\n", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) { return run(argc, argv); }
