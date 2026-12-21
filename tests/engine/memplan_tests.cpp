// memplan_tests.cpp - the start's memory plan (src/engine/memplan.h) on made-up machines, CPU only: the auto KV pool
// (grows with the share, gives way when it is short, keeps a set size), the auto snapshot pool against the free RAM
// and the GPU's shared segment, the refusals and their advice (the NVIDIA app's share, with the numbers), the caps a
// retry sets, and which start errors count as out of memory. The machines: this one (64 GiB share), a 32 GiB share,
// and a 128 GB machine of the same class whose start failed with a 96 GiB and then an 80 GiB share (2026-12-18).
// And unified memory (SystemMemory::unified, the DGX Spark under Linux): a 128 GB machine with enough free memory,
// too little, and the borderline, where the block and the pinned memory are planned out of one free figure.
// And a 64 GB machine (a user's report, 2026-12-19) with the gather tables pinned and in the share (--tables-gpu).
// And --plan while a server runs on the same port: its memory given back (without_server).
// And the many-agents sizing (2026-12-20, GitHub issue 6): the auto snapshot pool by slots and snap_stride, a set
// kv_gib that grows it too, and on unified memory the auto KV pool past 16 GiB up to every slot's context.
// And issue #4: the 64 GB machine with a 48 GiB share as its --plan reported it, where the plan now keeps the CUDA
// graphs and the driver's headroom free above the block, also for a pool of a set size.
// And --ngram-ssd: its page cache counted as plain RAM (PoolAsk::host_plain).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>

#include "src/engine/memplan.h"

namespace {

long long g_checks = 0, g_fails = 0;
bool expect(bool ok, const char* what) {
    ++g_checks;
    if (!ok && ++g_fails <= 40) std::printf("  FAIL %s\n", what);
    return ok;
}
bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

using namespace fp4;
using namespace fp4::engine;

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
constexpr double kMiB = 1024.0 * 1024.0;
uint64_t gib(double g) { return static_cast<uint64_t>(g * kGiB); }

// What the server needs with its defaults (192K context, 8 slots, BF16 pages), from its start-up lines: a block of
// ~24.9 GiB without the pool (28.69 GiB with a 3.75 GiB pool, 2026-12-11), 21,760 B per token, the plan's pinned
// tables 20.33 GiB, the loader's ring, the token history and the small regions, ~77 MB per snapshot.
PoolAsk server_defaults() {
    PoolAsk a;
    a.device_fixed = 24.9 * kGiB;
    a.page_cost = 21760.0 * 256;
    a.pinned_tables = 20.33 * kGiB;
    a.pinned_buffers = 96 * kMiB + 8.0 * 196608 * 4 + 64 * kMiB;
    a.snapshot_bytes = 76.8 * kMiB;
    return a;
}

// This machine (2026-12-18, DXGI and the counters): 64 GiB share, Windows 62.48 GiB, shared segment 46.48 GiB; the
// vision tower (1.6 GiB) and the display are in the share's use.
SystemMemory surface64() {
    SystemMemory m;
    m.share = 68704796672ull;
    m.share_used = gib(2.8);
    m.shared_segment = 49905668096ull;
    m.shared_used = gib(0.11);
    m.ram_total = gib(62.48);
    m.ram_free = gib(50.0);
    m.ram_installed = gib(128);
    return m;
}

// The reporting machine with a 96 GiB share: Windows 30.5 GiB, 17.5 free; its shared segment was not reported. Half
// of Windows' RAM is what Windows gives an adapter by default, and it fits what was seen at 80 GiB (below).
SystemMemory share96(bool segment) {
    SystemMemory m;
    m.share = gib(95.99);
    m.share_used = gib(3.0);
    m.shared_segment = segment ? gib(30.5 / 2) : 0;
    m.shared_used = gib(0.1);
    m.ram_total = gib(30.5);
    m.ram_free = gib(17.5);
    m.ram_installed = gib(128);
    return m;
}

// The same machine with the share lowered to 79.99 GiB: Windows 46.5 GiB. The defaults (64 snapshots) failed with
// "out of memory" at the first kernel after the pinned allocations, a fixed kv_gib (32 snapshots) ran.
SystemMemory share80(double segment_fraction) {
    SystemMemory m;
    m.share = gib(79.99);
    m.share_used = gib(3.0);
    m.shared_segment = gib(46.5 * segment_fraction);
    m.shared_used = gib(0.1);
    m.ram_total = gib(46.5);
    m.ram_free = gib(38.0);
    m.ram_installed = gib(128);
    return m;
}

void test_this_machine() {
    std::printf("this machine, 64 GiB share\n");
    const PoolPlan p = plan_pool(surface64(), server_defaults());
    std::printf("  %s\n", p.why.c_str());
    expect(p.ok, "64 GiB share: the defaults fit");
    expect(p.kv_auto && std::abs(p.kv_gib - kKvAutoMaxGiB) < 1e-9, "64 GiB share: the auto pool takes its 16 GiB");
    expect(p.snapshots == kSnapAutoLarge, "64 GiB share: 64 snapshots (the pool grew, room to spare)");
    expect(p.advice_text.empty(), "64 GiB share: no advice");
    expect(p.advice.min_gb == 32 && p.advice.max_gb >= 64, "64 GiB share: within the share range (32 GB the least: the "
                                                           "auto pool at its floor)");
    expect(has(p.why, "auto"), "the log line says auto");
}

void test_share32() {
    std::printf("32 GiB share with the vision tower\n");
    SystemMemory m = surface64();
    m.share = gib(31.99);
    m.share_used = gib(3.0);
    m.ram_total = gib(94.47), m.ram_free = gib(80), m.shared_segment = gib(75.58);
    const PoolPlan p = plan_pool(m, server_defaults());
    std::printf("  %s\n", p.why.c_str());
    expect(p.ok, "32 GiB share: fits");
    expect(p.kv_gib < kKvAutoMinGiB && p.kv_gib >= kKvAutoFloorGiB, "32 GiB share: the pool gives way below 4 GiB");
    expect(p.snapshots == kSnapAuto, "32 GiB share: 32 snapshots (the pool did not grow)");
    expect(p.device_bytes <= p.free_share, "32 GiB share: the block fits the free share");
}

void test_share96() {
    std::printf("128 GB machine, 96 GiB share\n");
    PoolPlan p = plan_pool(share96(true), server_defaults());
    std::printf("  %s\n  error: %s\n", p.why.c_str(), p.error.c_str());
    expect(!p.ok, "96 GiB share: refused");
    expect(has(p.error, "the GPU can map only"), "96 GiB share: the shared segment is named as the limit");
    expect(p.advice.max_gb == 80, "96 GiB share: at most 80 GB (the segment needs ~48 GiB of Windows RAM)");
    expect(has(p.error, "at most 80 GB") && has(p.error, "62 %") && has(p.error, "NVIDIA app > System > Advanced > GPU memory"),
           "96 GiB share: the advice gives the NVIDIA app's setting, 80 GB and 62 %");
    expect(has(p.error, "Task Manager"), "96 GiB share: the advice says how to check the share Windows applied");
    expect(has(p.error, "keeps 22.9 GiB"), "96 GiB share: the need of the default snapshot pool, not of the smallest");
    // without a shared segment figure: the free RAM alone, as the report's message (17.5 of 30.5 free)
    p = plan_pool(share96(false), server_defaults());
    std::printf("  error: %s\n", p.error.c_str());
    expect(!p.ok && has(p.error, "not enough free memory (RAM)") && has(p.error, "17.5 GiB of the 30.5 GiB"),
           "96 GiB share, no segment figure: the free-RAM message with the numbers");
    expect(has(p.error, "Close other programs") && has(p.error, "If that is not enough: give the GPU a smaller memory share"),
           "96 GiB share, no segment figure: close programs, then the smaller share");
    expect(p.advice.max_gb >= 85 && p.advice.max_gb <= 92, "96 GiB share, no segment figure: the RAM alone allows ~90 GB");
}

void test_share80() {
    std::printf("128 GB machine, 80 GiB share\n");
    // a shared segment of half of Windows' RAM: 64 snapshots would not leave the room, 32 fit (as the report found)
    PoolPlan p = plan_pool(share80(0.5), server_defaults());
    std::printf("  %s\n", p.why.c_str());
    expect(p.ok, "80 GiB share, half: fits");
    expect(std::abs(p.kv_gib - kKvAutoMaxGiB) < 1e-9, "80 GiB share, half: 16 GiB pool");
    expect(p.snapshots == kSnapAuto, "80 GiB share, half: 32 snapshots, not 64");
    expect(p.pinned_bytes <= p.pinned_room, "80 GiB share, half: the pinned total fits the segment");
    expect(p.advice_text.empty(), "80 GiB share, half: the share is within the range, no advice");
    // a set kv_gib, as the report's work-around: 32 snapshots
    PoolAsk set = server_defaults();
    set.kv_gib = 12;
    p = plan_pool(share80(0.5), set);
    expect(p.ok && !p.kv_auto && std::abs(p.kv_gib - 12) < 1e-9 && p.snapshots == kSnapAuto,
           "kv_gib 12: as set, 32 snapshots (more would not leave the pinned room here)");
    // a segment of three quarters (as this machine has): 64 fit
    p = plan_pool(share80(0.744), server_defaults());
    expect(p.ok && p.snapshots == kSnapAutoLarge, "80 GiB share, three quarters: 64 snapshots");
    // little free RAM: fewer snapshots rather than a refusal
    SystemMemory tight = share80(0.5);
    tight.ram_free = gib(21.8);
    p = plan_pool(tight, server_defaults());
    std::printf("  tight: %s\n", p.why.c_str());
    expect(p.ok && p.snapshots < kSnapAuto && p.snapshots >= kSnapAutoMin, "tight RAM: fewer snapshots, still a start");
    // set snapshots that do not fit: refused, no shrinking
    PoolAsk many = server_defaults();
    many.snapshots = 64;
    p = plan_pool(share80(0.5), many);
    expect(!p.ok && p.snapshots == 64 && has(p.error, "the GPU can map only"), "64 snapshots as set: refused with the reason");
}

void test_retry_caps() {
    std::printf("caps of a retry\n");
    PoolAsk a = server_defaults();
    a.kv_auto_max = 8;
    a.snapshots_auto_max = 32;
    PoolPlan p = plan_pool(surface64(), a);
    expect(p.ok && std::abs(p.kv_gib - 8) < 1e-9 && p.snapshots == 32, "caps 8 GiB / 32: kept");
    a.kv_auto_max = 4;
    a.snapshots_auto_max = 16;
    p = plan_pool(surface64(), a);
    expect(p.ok && std::abs(p.kv_gib - 4) < 1e-9 && p.snapshots == 16, "caps 4 GiB / 16: kept");
    expect(has(p.why, "at most 4.0 GiB"), "the log line names the cap");
}

void test_device() {
    std::printf("the share held by another program\n");
    SystemMemory m = surface64();
    m.share = gib(31.99);
    m.share_used = gib(10);
    const PoolPlan p = plan_pool(m, server_defaults());
    std::printf("  error: %s\n", p.error.c_str());
    expect(!p.ok && has(p.error, "not enough GPU memory") && has(p.error, "Close the other programs that use the GPU"),
           "share in use elsewhere: the GPU message, close the others");
    // Core::plan's view: the vision tower not yet allocated counts through device_before
    PoolAsk a = server_defaults();
    a.device_before = 1.6 * kGiB;
    SystemMemory idle = surface64();
    idle.share_used = gib(1.2);
    const PoolPlan q = plan_pool(idle, a);
    const PoolPlan r = plan_pool(surface64(), server_defaults());
    expect(std::abs(q.free_share - r.free_share) < 1e6, "device_before counts like memory already in use");
}

void test_unknowns() {
    std::printf("no RAM or segment figures\n");
    SystemMemory m = surface64();
    m.ram_free = 0, m.shared_segment = 0;
    const PoolPlan p = plan_pool(m, server_defaults());
    expect(p.ok && p.snapshots == kSnapAutoLarge, "unknown limits: no test, the start decides");
}

void test_advice() {
    std::printf("the share advice\n");
    SystemMemory small = surface64();
    small.ram_installed = gib(64), small.share = gib(32), small.ram_total = gib(31), small.ram_free = gib(25);
    small.shared_segment = gib(15.5);
    const ShareAdvice s = share_advice(small, 29 * kGiB, 22.9 * kGiB);
    const std::string t = share_advice_text(small, s);
    std::printf("  %s\n", t.c_str());
    expect(s.max_gb < s.min_gb && has(t, "too little memory"), "64 GB machine: too little memory for both");
    SystemMemory low = surface64();
    low.share = gib(24);
    const ShareAdvice l = share_advice(low, 29 * kGiB, 22.9 * kGiB);
    expect(has(share_advice_text(low, l), "larger memory share") && l.min_gb == 32, "a 24 GiB share: at least 32 GB");
}

// The smallest start of a 64 GB user's machine (server 0.4.4, 2026-12-19): --ctx 32768 --slots 1 --kv8 --kv-gib 0.45
// --no-vision, NIBBLER_SNAPSHOTS=0, as --plan measured it on this laptop: weights 23,289,275,392 B in the block, the
// block 23.97 GiB with the pool, the tables 21,751,857,152 B (20.26 GiB) and buffers 167,903,232 B pinned. With
// tables_gpu (CoreOptions::tables_gpu) the tables move from pinned_tables into device_fixed.
PoolAsk small_start(bool tables_gpu) {
    PoolAsk a;
    const double tables = 21751857152.0;
    a.device_fixed = 25738287872.0 - 0.45 * kGiB;   // --plan's device less the 0.45 GiB pool
    a.page_cost = 3001000.0;                        // kv8: 161 pages (41,216 tokens) in 0.45 GiB, as --plan said
    a.pinned_buffers = 167903232.0;
    a.snapshot_bytes = 76.8 * kMiB;
    a.kv_gib = 0.45;
    a.snapshots = 0;
    if (tables_gpu) a.device_fixed += tables;
    else a.pinned_tables = tables, a.tables_movable = tables;
    return a;
}

// A 64 GB machine as the user's error message gave it: Windows 30.7 GiB, shared GPU memory 15.4 GiB (half), so a share
// of ~32 GiB; and the same machine with a 48 GiB share (Windows ~14.7 GiB, its half 7.35 GiB). What Windows holds
// besides was not reported: 8 GiB held, little else on the GPU.
SystemMemory laptop64(double share_gib) {
    SystemMemory m;
    m.ram_installed = gib(64);
    m.share = gib(share_gib - 0.01);
    m.share_used = gib(1.2);   // the display
    m.ram_total = gib(share_gib < 40 ? 30.7 : 14.7);
    m.shared_segment = gib(share_gib < 40 ? 15.4 : 7.35);
    m.shared_used = gib(0.1);
    m.ram_free = m.ram_total - gib(share_gib < 40 ? 8.0 : 5.0);
    return m;
}

void test_tables_gpu() {
    std::printf("64 GB machine, the tables in the GPU share (--tables-gpu)\n");
    // 32 GiB share: refused off (the segment); on, the block (44.2 GiB) does not fit the share: the refusal names the
    // option together with the share that would fit
    PoolPlan off = plan_pool(laptop64(32), small_start(false));
    std::printf("  32 GiB share, off: device %.2f GiB, pinned %.2f GiB of room %.2f GiB\n  error: %s\n",
                off.device_bytes / kGiB, off.pinned_bytes / kGiB, off.pinned_room / kGiB, off.error.c_str());
    expect(!off.ok && has(off.error, "the GPU can map only 15.4 GiB"), "32 GiB share, off: refused, the shared segment named");
    expect(has(off.error, "--tables-gpu") && has(off.error, "\"tablesGpu\": true") && has(off.error, "(experimental"), "32 GiB share, off: the option and its key named");
    expect(has(off.error, "at least 48 GB"), "32 GiB share, off: with the option a share of at least 48 GB");
    expect(!has(off.error, "too little memory"), "32 GiB share, off: no 'too little memory' (the option makes room)");
    PoolPlan on = plan_pool(laptop64(32), small_start(true));
    std::printf("  32 GiB share, on: device %.2f GiB of %.2f GiB free, pinned %.2f GiB\n  error: %s\n",
                on.device_bytes / kGiB, on.free_share / kGiB, on.pinned_bytes / kGiB, on.error.c_str());
    expect(!on.ok && has(on.error, "not enough GPU memory") && has(on.error, "at least 48 GB"),
           "32 GiB share, on: the block does not fit the share; at least 48 GB");

    // 48 GiB share: off refused (7.35 GiB of shared memory for 20.4 GiB pinned), on fits
    off = plan_pool(laptop64(48), small_start(false));
    std::printf("  48 GiB share, off: device %.2f GiB, pinned %.2f GiB of room %.2f GiB\n  error: %s\n",
                off.device_bytes / kGiB, off.pinned_bytes / kGiB, off.pinned_room / kGiB, off.error.c_str());
    expect(!off.ok && (has(off.error, "the GPU can map only") || has(off.error, "not enough free memory (RAM)")),
           "48 GiB share, off: refused for the pinned memory");
    expect(has(off.error, "Start with --tables-gpu") && has(off.error, "where this start has room"),
           "48 GiB share, off: the refusal says the start fits with --tables-gpu");
    on = plan_pool(laptop64(48), small_start(true));
    std::printf("  48 GiB share, on: %s\n", on.why.c_str());
    expect(on.ok, "48 GiB share, on: fits");
    expect(on.device_bytes <= on.free_share && on.pinned_bytes <= on.pinned_room, "48 GiB share, on: both within their room");
    expect(on.pinned_bytes < 0.2 * kGiB && on.device_bytes > 44 * kGiB, "48 GiB share, on: 0.16 GiB pinned, a 44.2 GiB block");

    // the suggested 64 GB start (docs/memory.md): --tables-gpu --ctx 65536 --slots 1 --kv8 --kv-gib 1 --no-vision
    // --snapshots 8, as --plan measured it here: 44.85 GiB in the share (with the 1 GiB pool), 0.74 GiB pinned
    PoolAsk s8 = small_start(true);
    s8.device_fixed = 44.85 * kGiB - 1.0 * kGiB;
    s8.kv_gib = 1.0;
    s8.snapshots = 8;
    s8.pinned_buffers = 167903232.0 + 65536.0 * 4;
    const PoolPlan p8 = plan_pool(laptop64(48), s8);
    std::printf("  48 GiB share, suggested start with 8 snapshots: %s\n", p8.why.c_str());
    expect(p8.ok && p8.snapshots == 8, "48 GiB share: the suggested start with 8 snapshots fits");
    expect(p8.pinned_bytes < 0.8 * kGiB && p8.free_share - p8.device_bytes > 1.5 * kGiB,
           "48 GiB share, 8 snapshots: 0.74 GiB pinned, ~1.9 GiB of the share to spare");
    s8.snapshots = 32;
    expect(plan_pool(laptop64(48), s8).ok, "48 GiB share: 32 snapshots (2.3 GiB pinned) fit as well");
    expect(!plan_pool(laptop64(32), s8).ok, "32 GiB share: the suggested start does not fit");

    // the option changes nothing for a start that fits (this machine), and a refusal for want of GPU memory names
    // no tables option (it would only make the block larger)
    PoolAsk d = server_defaults();
    d.tables_movable = d.pinned_tables;
    const PoolPlan a = plan_pool(surface64(), d), b = plan_pool(surface64(), server_defaults());
    expect(a.ok && b.ok && a.kv_gib == b.kv_gib && a.snapshots == b.snapshots && a.device_bytes == b.device_bytes &&
               a.pinned_bytes == b.pinned_bytes,
           "a start that fits: the same plan with tables_movable given");
    SystemMemory busy = surface64();
    busy.share = gib(31.99), busy.share_used = gib(10);
    expect(!has(plan_pool(busy, d).error, "tables-gpu"), "a share too full: no tables option in the refusal");
    // the 96 GiB report machine: its RAM is short too, but the option makes room only in the share it already has
    const PoolPlan r = plan_pool(share96(true), d);
    std::printf("  96 GiB share: %s\n", r.error.c_str());
    expect(!r.ok && has(r.error, "--tables-gpu") && has(r.error, "where this start has room"),
           "96 GiB share: the option fits there (the share has the room)");
}

// A 128 GB machine with unified memory as gpu::system_memory() fills it on Linux (system_memory.h): the share is all
// the memory, its use is what is not available, no shared segment. 120 GiB of MemTotal is made up (what the system
// keeps of the 128 GB was not measured here); `free_gib` is MemAvailable.
SystemMemory unified128(double free_gib) {
    SystemMemory m;
    m.unified = true;
    m.share = m.ram_total = m.ram_installed = gib(120);
    m.ram_free = gib(free_gib);
    m.share_used = m.ram_total - m.ram_free;
    return m;
}

void test_unified() {
    std::printf("unified memory, 128 GB\n");
    const PoolAsk a = server_defaults();
    const double tables_buffers = a.pinned_tables + a.pinned_buffers;
    const double pinned32 = tables_buffers + 32 * a.snapshot_bytes;   // 22.89 GiB
    auto fits_free = [](const PoolPlan& p, double free_gib) { return p.device_bytes + p.pinned_bytes <= free_gib * kGiB; };

    // enough: both pools at their most, like this machine with a 64 GiB share
    PoolPlan p = plan_pool(unified128(110), a);
    std::printf("  %s\n", p.why.c_str());
    expect(p.ok, "110 GiB free: the defaults fit");
    expect(std::abs(p.kv_gib - kKvAutoMaxGiB) < 1e-9 && p.snapshots == kSnapAutoLarge, "110 GiB free: 16 GiB pool, 64 snapshots");
    expect(fits_free(p, 110), "110 GiB free: block + pinned within the free memory");
    expect(has(p.why, "unified memory") && !has(p.why, "share"), "the log line says unified and names no share");
    expect(p.advice_text.empty() && p.advice.min_gb == 0 && p.advice.max_gb == 0, "unified: no share advice, no share range");
    expect(std::abs(p.advice.installed_gib - 120) < 1e-9, "unified: the advice's memory is the machine's");

    // The reason for the rule: 45 GiB free hold the block (40.9 GiB with a 16 GiB pool) and hold the pinned memory
    // (25.3 GiB), but not both. Counted apart, as a machine with a share is, the plan would pass and the start fail.
    SystemMemory apart = unified128(45);
    apart.unified = false;
    p = plan_pool(apart, a);
    expect(p.ok && !fits_free(p, 45), "45 GiB free counted apart: passes, though block + pinned exceed the free memory");
    p = plan_pool(unified128(45), a);
    std::printf("  45 GiB free: %s\n", p.error.c_str());
    expect(!p.ok, "45 GiB free, unified: refused");
    expect(has(p.error, "not enough free memory for the model") && has(p.error, "45.0 GiB of this machine's 120.0 GiB"),
           "too little: one sentence with the free and the whole memory");
    expect(has(p.error, "for the GPU") && has(p.error, "of pinned memory") && has(p.error, "22.9 GiB"),
           "too little: both needs are named, the pinned one with the default snapshot pool");
    expect(has(p.error, "other programs hold 75.0 GiB") && has(p.error, "Close other programs"),
           "too little: what the others hold, and what to do");
    expect(!has(p.error, "NVIDIA app") && !has(p.error, "Windows") && !has(p.error, "share") && !has(p.error, "Task Manager"),
           "too little: no word of a share, the NVIDIA app or Windows");
    expect(!memory_failure(p.error), "the plan's refusal is final (no retry)");

    // in between: the KV pool gives way step by step, the pinned memory keeps its 32 snapshots
    p = plan_pool(unified128(60), a);   // 60 - 22.89 pinned = 37.11 for the block: 2.21 above a 4 GiB pool + reserve
    std::printf("  60 GiB free: %s\n", p.why.c_str());
    expect(p.ok && p.kv_gib > 6.1 && p.kv_gib < 6.3, "60 GiB free: the pool grows by what is free above the reserve (6.2 GiB)");
    // 64 snapshots would leave less than 4 GiB of the free memory, 48 do not (before 2026-12-20: 64 or 32, so 32)
    expect(p.snapshots == 48 && has(p.why, "space for 48 of 64") && p.pinned_bytes + kPinnedGrowRoomGiB * kGiB <= p.pinned_room,
           "60 GiB free: 48 snapshots, the 4 GiB margin kept");
    expect(fits_free(p, 60), "60 GiB free: block + pinned within the free memory");
    p = plan_pool(unified128(53), a);
    expect(p.ok && std::abs(p.kv_gib - kKvAutoMinGiB) < 1e-9 && p.snapshots == kSnapAuto && fits_free(p, 53),
           "53 GiB free: the 4 GiB minimum, 32 snapshots");
    p = plan_pool(unified128(50), a);
    std::printf("  50 GiB free: %s\n", p.why.c_str());
    expect(p.ok && p.kv_gib < kKvAutoMinGiB && p.kv_gib >= kKvAutoFloorGiB && fits_free(p, 50),
           "50 GiB free: the pool gives way below 4 GiB");
    expect(has(p.why, "the free memory is") && p.snapshots == kSnapAuto, "50 GiB free: the line says the memory is short");

    // the borderline: the block with the pool at its 1 GiB floor (25.9 GiB) and the 1 GiB headroom above it (since
    // 2026-12-20, issue #4) beside the pinned 22.89 GiB = 49.79 GiB
    const double least = (a.device_fixed + pinned32) / kGiB + kKvAutoFloorGiB + kKvAutoHeadroomGiB;
    p = plan_pool(unified128(least + 0.05), a);
    expect(p.ok && p.kv_gib < kKvAutoFloorGiB + 0.06 && p.snapshots == kSnapAuto && fits_free(p, least + 0.05),
           "just above the least: starts with the pool at its floor");
    p = plan_pool(unified128(least - 0.05), a);
    expect(!p.ok && has(p.error, "not enough free memory for the model"), "just below the least: refused");
    // every free figure in steps of 0.25 GiB: a plan that passes fits the free memory, and it passes from the least on
    bool sound = true, edge = true;
    for (double f = 20; f <= 119; f += 0.25) {
        const PoolPlan q = plan_pool(unified128(f), a);
        sound = sound && (!q.ok || fits_free(q, f));
        edge = edge && (q.ok == (f >= least));
    }
    expect(sound, "any free memory: a plan that passes keeps block + pinned within it");
    expect(edge, "any free memory: refused below the least (49.79 GiB), a start from there on");

    // set values are kept or refused, never shrunk; the refusal says which setting helps
    PoolAsk set = a;
    set.kv_gib = 16;
    p = plan_pool(unified128(60), set);
    expect(!p.ok && !p.kv_auto && has(p.error, "kvGib"), "kv_gib 16 with 60 GiB free: refused, with the setting to lower");
    set.kv_gib = 8;
    p = plan_pool(unified128(60), set);
    expect(p.ok && std::abs(p.kv_gib - 8) < 1e-9 && p.snapshots == kSnapAuto && fits_free(p, 60), "kv_gib 8 with 60 GiB free: as set");
    PoolAsk host = a;
    host.pinned_host = 8 * kGiB;
    p = plan_pool(unified128(52), host);
    expect(!p.ok && has(p.error, "host tier") && has(p.error, "hostCacheGib"), "a host tier that does not fit: named, with its setting");

    // memory the server takes before the engine counts once, like memory in use
    PoolAsk before = a;
    before.device_before = 1.6 * kGiB;
    const PoolPlan q = plan_pool(unified128(61.6), before), r = plan_pool(unified128(60), a);
    expect(q.ok && r.ok && std::abs(q.kv_gib - r.kv_gib) < 1e-6 && q.snapshots == r.snapshots,
           "device_before counts like memory already in use");
    // a retry's caps
    PoolAsk cap = a;
    cap.kv_auto_max = 8, cap.snapshots_auto_max = 16;
    p = plan_pool(unified128(110), cap);
    expect(p.ok && std::abs(p.kv_gib - 8) < 1e-9 && p.snapshots == 16, "caps 8 GiB / 16 hold on unified memory");

    // a machine too small as a whole: said so, with the need
    SystemMemory small = unified128(44);
    small.share = small.ram_total = small.ram_installed = gib(46);
    small.share_used = small.ram_total - small.ram_free;
    p = plan_pool(small, a);
    std::printf("  46 GiB machine: %s\n", p.error.c_str());
    expect(!p.ok && has(p.error, "This machine has too little memory for the model") && has(p.error, "of 46 GiB"),
           "a 46 GiB unified machine: too little memory as a whole");
}

void test_memory_failure() {
    std::printf("which errors are out of memory\n");
    expect(memory_failure("kern::draft_screen_build(dmodel, draft_screen, ...): out of memory (2)"),
           "a CUDA out of memory");
    expect(memory_failure("relayout_experts(...): out of memory (2)"), "the relayout's out of memory");
    expect(memory_failure("placement check failed:\n  spilled 0.33 GiB"), "a spilled block");
    expect(!memory_failure("not enough free memory (RAM) for the model: ..."), "the plan's own refusal is final");
    expect(!memory_failure("not enough GPU memory: the model needs ..."), "the share refusal is final");
    expect(!memory_failure("tensor x not loaded"), "anything else");
}

// --plan while a server runs on the same port (the Nibbler app's memory preview): the server's memory is given back
// (without_server) and the plan is the one of the idle machine. The server as this machine's defaults load it
// (docs/memory.md): 41.9 GiB in the share with the 16 GiB pool and the vision tower, 25.1 GiB of pinned Windows RAM.
void test_running_server() {
    std::printf("a server running on the port\n");
    const uint64_t device = gib(41.9), shared = gib(25.1);
    const SystemMemory idle = surface64();
    SystemMemory busy = idle;
    busy.share_used += device, busy.shared_used += shared, busy.ram_free -= shared;
    const PoolPlan with = plan_pool(busy, server_defaults());
    std::printf("  counted as used: %s\n", with.ok ? with.why.c_str() : with.error.c_str());
    expect(!with.ok || with.kv_gib < kKvAutoMinGiB, "counted as used, the server's memory leaves the defaults no room "
                                                    "(the wrong answer the plan gave)");
    const SystemMemory back = without_server(busy, device, shared);
    expect(back.share_used == idle.share_used && back.shared_used == idle.shared_used && back.ram_free == idle.ram_free,
           "without_server gives back exactly what the server held (share, shared segment, free RAM)");
    expect(back.share == idle.share && back.shared_segment == idle.shared_segment && back.ram_total == idle.ram_total &&
               back.ram_installed == idle.ram_installed && !back.unified,
           "and leaves the sizes alone");
    const PoolPlan a = plan_pool(back, server_defaults()), b = plan_pool(idle, server_defaults());
    std::printf("  as if stopped: %s\n", a.why.c_str());
    expect(a.ok && a.ok == b.ok && a.kv_gib == b.kv_gib && a.snapshots == b.snapshots && a.advice_text == b.advice_text,
           "as if stopped: the idle machine's plan (fits, the same pools, no advice)");

    // never below zero in use, never more free RAM than Windows has, unknown stays unknown
    SystemMemory odd = idle;
    odd.share_used = gib(1), odd.shared_used = gib(1), odd.ram_free = gib(60);
    const SystemMemory c = without_server(odd, device, shared);
    expect(c.share_used == 0 && c.shared_used == 0 && c.ram_free == odd.ram_total, "clamped: 0 in use, free RAM at most the total");
    odd.ram_free = 0;
    expect(without_server(odd, device, shared).ram_free == 0, "free RAM unknown (0): stays unknown");
    expect(without_server(idle, 0, 0).share_used == idle.share_used, "nothing held: nothing changes");

    // the rest of its resident RAM comes back as free RAM, not as shared GPU memory
    const SystemMemory w = without_server(busy, device, shared, gib(1.15));
    expect(w.ram_free == idle.ram_free + gib(1.15) && w.shared_used == idle.shared_used, "its other RAM: free RAM only");

    // unified memory: the block and the pinned memory come back to the one pool
    const SystemMemory u = without_server(unified128(45), gib(30), gib(25));
    expect(u.ram_free == gib(100) && u.share_used == gib(20) && u.shared_used == 0,
           "unified: both come back as free memory (45 + 55 GiB free)");
    expect(plan_pool(u, server_defaults()).ok && !plan_pool(unified128(45), server_defaults()).ok,
           "unified: refused with the server counted, fits without it");
}

// The many-agents sizing (memplan.h kSnapAutoPerSlot, kKvAutoMaxUnifiedGiB): GitHub issue 6, 8 coding agents to 240K
// tokens each on a DGX Spark, whose conversations were evicted (16 GiB of pool, 32 snapshots with a set kv_gib).
PoolAsk agents_ask(int slots, int context, bool kv8, bool stride) {
    PoolAsk a = server_defaults();
    a.slots = slots, a.context = context, a.snap_stride = stride;
    a.page_cost = (kv8 ? 11680.0 : 21760.0) * 256;
    a.pinned_buffers = 96 * kMiB + 8.0 * context * 4 + 64 * kMiB;
    return a;
}

void test_many_agents() {
    std::printf("many agents: snapshots by slots and snap_stride, the unified KV cap\n");
    // this machine (64 GiB share): 8 slots 64 as before, 96 with snap_stride, 16 slots 128; the KV pool stays 16 GiB
    PoolPlan p = plan_pool(surface64(), agents_ask(8, 524288, false, false));
    expect(p.ok && std::abs(p.kv_gib - kKvAutoMaxGiB) < 1e-9 && p.snapshots == 64, "64 GiB share, 8 slots: 16 GiB, 64 snapshots");
    p = plan_pool(surface64(), agents_ask(8, 524288, false, true));
    std::printf("  %s\n", p.why.c_str());
    expect(p.ok && p.snapshots == 96, "64 GiB share, 8 slots, snap_stride: 96 snapshots");
    p = plan_pool(surface64(), agents_ask(16, 262144, false, false));
    expect(p.ok && p.snapshots == kSnapAutoMax, "64 GiB share, 16 slots: 128 snapshots");
    p = plan_pool(surface64(), agents_ask(32, 131072, true, true));
    expect(p.ok && p.snapshots == kSnapAutoMax, "32 slots with snap_stride: at most 128");
    p = plan_pool(surface64(), agents_ask(4, 524288, false, false));
    expect(p.ok && p.snapshots == 64, "4 slots: still 64 when the pool grew");
    p = plan_pool(surface64(), agents_ask(8, 524288, true, false));
    expect(p.ok && std::abs(p.kv_gib - kKvAutoMaxGiB) < 1e-9, "Windows, kv8: the 16 GiB cap stays");
    // a set kv_gib larger than the minimum grows the snapshot pool too (before: 32); one at the minimum does not
    PoolAsk set = agents_ask(8, 262144, true, true);
    set.kv_gib = 12;
    p = plan_pool(surface64(), set);
    expect(p.ok && !p.kv_auto && p.snapshots == 96, "kv_gib 12 with snap_stride: 96 snapshots");
    set.kv_gib = 4;
    p = plan_pool(surface64(), set);
    expect(p.ok && p.snapshots == kSnapAuto, "kv_gib 4: 32 snapshots");
    // pinned room for 64 but not for 96: steps of 16 down
    SystemMemory tight = surface64();
    tight.ram_free = gib(30.0);   // 20.3 tables + 64 x 0.075 + 4 GiB margin fits, 96 does not
    p = plan_pool(tight, agents_ask(8, 524288, false, true));
    std::printf("  tight: %s\n", p.why.c_str());
    expect(p.ok && p.snapshots > kSnapAuto && p.snapshots < 96 && p.pinned_bytes + kPinnedGrowRoomGiB * kGiB <= p.pinned_room,
           "tight pinned room: between 32 and 96, the margin kept");
    // a retry's cap wins
    PoolAsk capped = agents_ask(8, 524288, false, true);
    capped.snapshots_auto_max = 48;
    p = plan_pool(surface64(), capped);
    expect(p.ok && p.snapshots == 48, "a retry's cap of 48: 48");

    // unified memory, ~118 GiB free (the Spark's report): 8 slots, 256K, kv8, snap_stride -> every slot's context and
    // a quarter (8 x 262,144 x 11,680 B = 22.8 GiB, x 1.25 -> 29 GiB), 96 snapshots
    p = plan_pool(unified128(118), agents_ask(8, 262144, true, true));
    std::printf("  spark, 8 x 256K, kv8: %s\n", p.why.c_str());
    expect(p.ok && std::abs(p.kv_gib - 29) < 1e-9 && p.snapshots == 96, "unified, 8 x 256K kv8: 29 GiB pool, 96 snapshots");
    expect(p.kv_pages * 256.0 >= 8 * 262144.0, "unified, 8 x 256K kv8: every slot's whole context fits");
    // the installer's defaults (192K, BF16): 8 x 196,608 x 21,760 B = 31.9 GiB, x 1.25 -> 40 GiB
    p = plan_pool(unified128(118), agents_ask(8, 196608, false, false));
    std::printf("  spark, installer defaults: %s\n", p.why.c_str());
    expect(p.ok && std::abs(p.kv_gib - 40) < 1e-9 && p.snapshots == 64, "unified, 8 x 192K BF16: 40 GiB pool, 64 snapshots");
    // the server's defaults (512K, BF16) want 106 GiB: at most 64, and kUnifiedKeepGiB stays free
    p = plan_pool(unified128(118), agents_ask(8, 524288, false, false));
    expect(p.ok && p.kv_gib <= kKvAutoMaxUnifiedGiB && p.kv_gib > kKvAutoMaxGiB, "unified, 8 x 512K: more than 16, at most 64");
    const PoolAsk big = agents_ask(8, 524288, false, false);
    const double pinned32 = big.pinned_tables + big.pinned_buffers + 32 * big.snapshot_bytes;
    expect(p.device_bytes + pinned32 + (kKvAutoReserveGiB + kUnifiedKeepGiB) * kGiB <= 118 * kGiB + 1e6 &&
               p.device_bytes + p.pinned_bytes + kPinnedGrowRoomGiB * kGiB <= 118 * kGiB,
           "unified, 8 x 512K: the reserve and the kept memory stay free (the snapshots' growth keeps its own margin)");
    // less free memory: back to 16, never below what the old rule gave
    p = plan_pool(unified128(70), agents_ask(8, 262144, true, true));
    std::printf("  spark, 70 GiB free: %s\n", p.why.c_str());
    expect(p.ok && std::abs(p.kv_gib - kKvAutoMaxGiB) < 1e-9, "unified, 70 GiB free: 16 GiB (the growth keeps 10 GiB free)");
    p = plan_pool(unified128(118), agents_ask(1, 32768, true, false));
    expect(p.ok && std::abs(p.kv_gib - kKvAutoMaxGiB) < 1e-9, "unified, one 32K slot: the 16 GiB floor of the cap");
    // a retry halves it as before
    PoolAsk retry = agents_ask(8, 262144, true, true);
    retry.kv_auto_max = 14;
    p = plan_pool(unified128(118), retry);
    expect(p.ok && std::abs(p.kv_gib - 14) < 1e-9, "unified, a retry's cap of 14 GiB: 14");
}

// Issue #4 (2026-12-19): a 64 GB machine with a 48 GiB share, server 0.4.5, --tables-gpu --ctx 65536 --slots 1 --kv8
// --kv-gib 1 --no-vision --snapshots 8. Its --plan, byte for byte: the share, its use, the shared segment, the RAM, the
// block (48,159,664,896 B with the 1 GiB pool of 359 pages), 8 snapshots of 78,036,992 B, 168,034,304 B of buffers.
// The start then ran out of memory instantiating the graphs, 2.56 GiB above the block by the counters. graph_bytes:
// Core's estimate for this start (0.17 GiB; 0.12 measured on this laptop).
SystemMemory issue4_machine() {
    SystemMemory m;
    m.share = 51524927488ull;
    m.share_used = 614842368ull;
    m.shared_segment = 7907182592ull;
    m.shared_used = 103530496ull;
    m.ram_total = 15814365184ull;
    m.ram_free = 5230870528ull;
    m.ram_installed = 68719476736ull;
    return m;
}

PoolAsk issue4_start(double kv_gib) {
    PoolAsk a;
    a.page_cost = 1073438720.0 / 359;
    a.device_fixed = 48159664896.0 - 359 * a.page_cost;
    a.graph_bytes = 0.1706 * kGiB;
    a.pinned_buffers = 168034304.0;
    a.snapshot_bytes = 78036992.0;
    a.kv_gib = kv_gib;
    a.snapshots = 8;
    return a;
}

void test_issue4() {
    std::printf("issue #4: 64 GB machine, 48 GiB share, the CUDA graphs above the block\n");
    const SystemMemory m = issue4_machine();
    PoolPlan p = plan_pool(m, issue4_start(1.0));
    std::printf("  kv 1 GiB: %s\n", p.why.c_str());
    expect(p.ok, "the reported start (1 GiB pool) fits with its graphs and the headroom");
    expect(std::abs(p.free_share / kGiB - 47.41) < 0.01 && std::abs(p.device_bytes / kGiB - 44.85) < 0.01,
           "the plan's figures are the report's: 44.85 GiB of 47.41 GiB free");
    expect(std::abs(p.device_need - p.device_bytes - 0.1706 * kGiB - kKvAutoHeadroomGiB * kGiB) < 1.0,
           "device_need: the block, the graphs and the headroom");
    expect(has(p.why, "0.17 GiB for the CUDA graphs") && has(p.why, "1 GiB of headroom"), "the log line names both");
    expect(p.advice.min_gb == 48 && p.advice_text.empty(), "the share fits: at least 48 GB, no advice");
    // the NVIDIA app sets at most 3/4 of the installed memory: 48 GB of 64 (the user tried 50); a machine whose RAM
    // would allow more is still told at most 48
    SystemMemory roomy = m;
    roomy.ram_free = roomy.ram_total - gib(1);
    roomy.shared_segment = gib(12);
    ShareAdvice cap = share_advice(roomy, 30 * kGiB, 0.5 * kGiB);
    std::printf("  64 GB machine, little held: share %d..%d GB\n", cap.min_gb, cap.max_gb);
    expect(cap.max_gb == 48, "64 GB machine: at most 48 GB, the NVIDIA app's cap (3/4), even with RAM to spare");
    expect(share_advice(laptop64(48), 30 * kGiB, 0.5 * kGiB).max_gb <= 48, "laptop64: never more than 48 GB");
    // the user's working start with pictures (2026-12-20: 81,920 context, 4,096-row chunks, a 32 MiB picture cache;
    // dedicated 47.6 of 48 GB in use): block, tower and graphs 45.62 GiB. The 8 GB step would say 56 GB, which the
    // NVIDIA app cannot set there; 48 it is
    ShareAdvice vis = share_advice(m, 45.62 * kGiB, 0.74 * kGiB);
    std::printf("  64 GB machine, the user's start with pictures: share %d..%d GB\n", vis.min_gb, vis.max_gb);
    expect(vis.min_gb == 48 && vis.max_gb == 48, "the user's start with pictures: 48 GB, not 56");
    expect(share_advice(m, 47.5 * kGiB, 0.74 * kGiB).min_gb == 56, "a block the cap cannot hold still asks for more");

    // a set pool that fills the share: before, only the block was tested (it fits); now the graphs and the headroom
    // count too, and the refusal names them and the setting to lower
    p = plan_pool(m, issue4_start(2.5));
    std::printf("  kv 2.5 GiB: %s\n", p.error.c_str());
    expect(p.device_bytes <= p.free_share, "kv 2.5 GiB: the block alone would fit (the old test)");
    expect(!p.ok && has(p.error, "for the CUDA graphs") && has(p.error, "headroom") && has(p.error, "--kv-gib"),
           "kv 2.5 GiB: refused, the graphs and the headroom named, and --kv-gib");
    // the edge: a set pool fits exactly when the block, the graphs and the headroom fit the free share
    bool edge = true;
    for (double kv = 0.5; kv <= 3.0; kv += 0.05) {
        const PoolPlan q = plan_pool(m, issue4_start(kv));
        edge = edge && (q.ok == (q.device_bytes + 0.1706 * kGiB + kKvAutoHeadroomGiB * kGiB <= q.free_share));
    }
    expect(edge, "kv 0.5..3 GiB: ok exactly when block + graphs + headroom <= the free share");
    // the graphs of a large start (0.38 GiB measured) push the same pool over the edge
    PoolAsk big = issue4_start(2.0);
    expect(plan_pool(m, big).ok, "kv 2 GiB, 0.17 GiB of graphs: fits");
    big.graph_bytes = 0.7 * kGiB;
    expect(!plan_pool(m, big).ok, "kv 2 GiB, 0.7 GiB of graphs: refused");

    // an auto pool gives way by the graphs' bytes when the share is short (32 GiB share with the vision tower)
    SystemMemory s32 = surface64();
    s32.share = gib(31.99);
    s32.share_used = gib(3.0);
    s32.ram_total = gib(94.47), s32.ram_free = gib(80), s32.shared_segment = gib(75.58);
    PoolAsk d = server_defaults();
    const PoolPlan without = plan_pool(s32, d);
    d.graph_bytes = 0.3 * kGiB;
    const PoolPlan with = plan_pool(s32, d);
    expect(with.ok && std::abs((without.kv_gib - with.kv_gib) - 0.3) < 0.01,
           "32 GiB share: the auto pool is 0.3 GiB smaller with 0.3 GiB of graphs");
    // a share with room: the auto pool's reserve already holds the graphs, nothing changes
    expect(plan_pool(surface64(), d).kv_gib == plan_pool(surface64(), server_defaults()).kv_gib,
           "64 GiB share: the auto pool is the same with the graphs");
}

}  // namespace

// --ngram-ssd: the n-gram table (19.07 GiB) leaves the block, and its page cache (PoolAsk::host_plain, 1 GiB by
// default) is plain RAM: taken from the free RAM before the pinned memory, not from the shared segment; on unified
// memory from the one free figure the block also comes out of.
void test_ngram_ssd() {
    std::printf("64 GB machine, --tables-gpu with the n-gram table on the SSD (--ngram-ssd)\n");
    const double ngram_table = 160003584.0 * 128;   // 1,250,028 rows of 128 bytes in each of 128 shards
    PoolAsk a = small_start(true);
    a.device_fixed -= ngram_table;
    a.host_plain = 1.0 * kGiB;
    PoolPlan p = plan_pool(laptop64(32), a);
    std::printf("  32 GiB share: %s\n", p.ok ? p.why.c_str() : p.error.c_str());
    expect(p.ok && p.device_bytes < 26 * kGiB, "32 GiB share: fits with the table on the SSD (block under 26 GiB)");
    PoolAsk b = a;
    b.host_plain = 0;
    expect(std::abs(plan_pool(laptop64(32), b).pinned_room - p.pinned_room) < 1.0,
           "32 GiB share: the page cache leaves the pinned room alone when the shared segment is the limit");

    // little free RAM: the pinned memory fits without the page cache, not with it; the refusal names the cache
    SystemMemory m = laptop64(48);
    m.ram_free = gib(1.1);
    expect(plan_pool(m, b).ok, "1.1 GiB free RAM, no page cache: fits");
    p = plan_pool(m, a);
    std::printf("  1.1 GiB free RAM, 1 GiB page cache: %s\n", p.error.c_str());
    expect(!p.ok && has(p.error, "not enough free memory (RAM)") && has(p.error, "n-gram page cache"),
           "1.1 GiB free RAM, 1 GiB page cache: refused, the cache named");
    expect(has(p.error, "--ngram-cache-mib"), "the refusal says how to make the cache smaller");

    // unified memory: the cache comes out of what the block may take
    PoolAsk u = server_defaults();
    u.kv_gib = 4;
    const PoolPlan u0 = plan_pool(unified128(110), u);
    u.host_plain = 1.0 * kGiB;
    const PoolPlan u1 = plan_pool(unified128(110), u);
    expect(u0.ok && u1.ok && std::abs((u0.free_share - u1.free_share) - 1.0 * kGiB) < 1.0,
           "unified: the block's free figure is 1 GiB less with the page cache");
}

int main() {
    const auto t0 = std::chrono::steady_clock::now();
    test_this_machine();
    test_share32();
    test_share96();
    test_share80();
    test_retry_caps();
    test_device();
    test_unknowns();
    test_advice();
    test_tables_gpu();
    test_unified();
    test_many_agents();
    test_memory_failure();
    test_running_server();
    test_issue4();
    test_ngram_ssd();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("engine_memplan_tests: %lld checks, %lld failed (%.2f s)\n", g_checks, g_fails, s);
    return g_fails == 0 ? 0 : 1;
}
