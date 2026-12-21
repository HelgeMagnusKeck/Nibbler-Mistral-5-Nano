// memplan.h - the start's memory plan (src/engine README "Memory plan"): from the machine's numbers (SystemMemory) and
// what the engine needs, the size of the automatic KV pool and of the snapshot pool, whether the pinned Windows RAM
// fits, and for a machine without the room one sentence that says what to do, with the NVIDIA app's numbers.
// Pure arithmetic: Core::open and Core::plan feed it real numbers, tests/engine/memplan_tests.cpp made-up machines.
// A start refused for want of pinned room is planned once more with the gather tables in the device block
// (--tables-gpu, PoolAsk::tables_movable); when that fits, or would with another share, the refusal says so.
//
// Unified memory (SystemMemory::unified: the DGX Spark under Linux, where cudaMalloc and pinned host memory come out
// of the one pool the programs use too) runs the same plan. There the "share" is all the memory and its free part is
// MemAvailable, the same figure as the free RAM, so the two tests would each count the other's memory as free. The
// rule: the pinned memory is taken off the free memory first, at its usual size (tables, buffers, host tier, the
// snapshot pool as set or 32 entries), and the block with the KV pool is planned against the rest with the same
// reserve, floor and headroom; the snapshot pool then grows to 64 only with kPinnedGrowRoomGiB left after the block.
// So a short machine loses KV pool first (down to the floor), never the tables, and is refused with one sentence
// that names both needs. No share advice there: nothing can be set.
#pragma once

#include <string>
#include <string_view>

#include "src/gpu/system_memory.h"

namespace fp4::engine {

// Auto KV pool (CoreOptions::kv_gib 0, the server's default; 2026-12-10, branch pr-kvauto): the conversation cache
// keeps idle conversations in the pool until it is full, so its size decides how many long conversations resume in
// ~60 ms instead of a cold read (4 GiB = 197,376 tokens for all of them). The pool starts at the minimum and takes the
// free share above the block and the reserve (the display's surfaces and the driver's reserve, ~2.3 GiB of a 32 GiB
// share, the CUDA graphs and modules the start builds after the block, plus room for other programs), up to the
// maximum: a 32 GiB share keeps 4 GiB, a 64 GiB share gets 16 (789,504 tokens).
// When even the minimum does not fit, the pool gives way down to the floor: the vision tower and its picture cache
// (1.7 GiB, loaded before the engine) leave a 32 GiB share too little for a 4 GiB pool. The headroom is what the
// driver keeps beyond what the adapter counter shows: 2026-12-11, 32 GiB share with images, a 28.69 GiB block with
// 0.43 GiB of the free share left over spilled 0.33 GiB, so ~0.76 GiB; 1 GiB keeps a margin. 2026-12-20, a 64 GiB
// share made to look like 46.6 GiB (NIBBLER_DEV_SHARE_FREE_GIB): a 44.85 GiB block with 0.20 GiB left spilled 0.31 GiB,
// ~0.5 GiB; with 0.75 GiB left it and 0.12 GiB of graphs stayed in the share.
// Since 2026-12-20 (issue #4) every plan, also one with a set pool, keeps PoolAsk::graph_bytes (the CUDA graphs, built
// in the share after the block) and the headroom free above the block: a 64 GB machine with a 48 GiB share and a set
// 1 GiB pool passed the plan with 2.56 GiB free above its block and then ran out of memory instantiating the graphs.
// They needed 0.99 GiB then, 0.87 of it the local memory a bulk-copy routine made the driver reserve (fixed in
// src/kern/hc/device.cuh), 0.12 GiB now. The share alone does not explain why 0.99 GiB did not fit 2.56: the same
// user's later start (0.4.5, pictures on, 4,096-row chunks) held more of the share, 47.6 of 48 GB, and ran. Windows'
// commit limit, then nearly full (59 of 60.7 GB), is a candidate (docs/memory.md, 64 GB); the headroom stays at the
// measured 1 GiB.
inline constexpr double kKvAutoMinGiB = 4.0;
inline constexpr double kKvAutoMaxGiB = 16.0;
inline constexpr double kKvAutoReserveGiB = 6.0;
inline constexpr double kKvAutoFloorGiB = 1.0;
inline constexpr double kKvAutoHeadroomGiB = 1.0;
// Unified memory (2026-12-20, the DGX Spark's many-agents report, GitHub issue 6): 16 GiB holds 0.79M tokens (1.47M
// with kv8), too few for 8 agents whose conversations reach 240K tokens each; they were evicted and read again cold.
// There the auto pool may grow past kKvAutoMaxGiB up to what every slot's whole context needs plus a quarter for idle
// conversations (PoolAsk::slots x context), at most kKvAutoMaxUnifiedGiB, and the part above kKvAutoMaxGiB leaves
// kUnifiedKeepGiB more of the free memory to the machine's other programs (the agents, their tools). Windows keeps 16
// (unchanged): there the pool comes out of the GPU share the user set, and --kv-gib asks for more when wanted.
inline constexpr double kKvAutoMaxUnifiedGiB = 64.0;
inline constexpr double kKvAutoAllSlotsShare = 1.25;
inline constexpr double kUnifiedKeepGiB = 10.0;
// Auto snapshot pool (CoreOptions::snapshots -1): 32 entries (~2.4 GiB pinned); when the KV pool is larger than
// kKvAutoMinGiB (auto or as set: more conversations stay, so more snapshots pay) 8 per slot (a conversation keeps up to
// 4, cache.h, and the newer turn of an agent often opens a second one beside its older idle one before that goes), at
// least 64, half as many again with snap_stride (its long reads cut more of them), at most kSnapAutoMax, as far as the
// pinned total still leaves kPinnedGrowRoomGiB of both the free RAM and the free shared segment (else in steps of 16
// down to 32). A full pool takes idle conversations' older entries first and evicts whole idle conversations only
// when each is down to the entry it resumes from (ConvCache::alloc_snap, since 2026-12-20), so too few still cost cold reads.
// (Before 2026-12-20: 64 only when the auto KV pool grew; a fixed kv_gib kept 32.) A machine short of pinned room gets
// fewer, down to kSnapAutoMin, before it is refused.
// 2026-12-18: a 128 GB machine with an 80 GiB share (46.5 GiB for Windows) failed with "out of memory" at the first
// kernel after the pinned allocations with 64 entries and started with 32 (a fixed kv_gib keeps 32): the larger pool
// had passed the free-RAM test with no margin, and most likely did not fit the GPU's shared segment.
inline constexpr int kSnapAuto = 32;
inline constexpr int kSnapAutoLarge = 64;
inline constexpr int kSnapAutoPerSlot = 8;
inline constexpr int kSnapAutoMax = 128;
inline constexpr int kSnapAutoMin = 8;
inline constexpr double kPinnedGrowRoomGiB = 4.0;

// The GPU share in whole GB (GiB, as the NVIDIA app counts) that fits the model: at least min_gb for the device
// block, at most max_gb so Windows keeps the RAM the pinned memory and its own programs need (what they hold now, at
// most 16 GiB of it) and the GPU's shared segment, a fixed fraction of Windows' RAM, holds the pinned memory. max_gb <
// min_gb: the machine has too little memory for both.
struct ShareAdvice {
    int min_gb = 0;
    int max_gb = 0;
    double installed_gib = 0;    // the memory modules (or Windows' RAM + the share where unknown)
    double windows_gib = 0;      // what Windows has with a share of max_gb
    // Unified memory: min_gb and max_gb are 0 (no share to set), installed_gib is the machine's memory and
    // windows_gib what the model needs of it.
};

// What the start needs; the plan sizes the two pools from it.
struct PoolAsk {
    double device_fixed = 0;     // bytes of the device block without the KV pool: weights, engine buffers, margin
    double device_before = 0;    // device bytes the server takes before the engine that the counters do not show
                                 // yet (Core::plan: the vision tower; a real start has allocated it already)
    double graph_bytes = 0;      // device bytes the start takes in the share after the block: the CUDA graphs
                                 // (Core's estimate from the graphs the options build; 0.12 GiB measured for the 64 GB
                                 // start, 0.38 GiB for 16 slots with wide rounds and 16,384-row chunks)
    double page_cost = 0;        // bytes of the pool per KV page (the page, and with Key16 its copy's block)
    double pinned_tables = 0;    // pinned Windows RAM of the weights (n-gram table, embedding)
    double tables_movable = 0;   // the bytes of pinned_tables that --tables-gpu would move into the device block (0
                                 // when it is on: the tables are in device_fixed then). A refusal for want of pinned
                                 // room says whether the start would fit with them moved
    double pinned_buffers = 0;   // pinned buffers: the loader's read ring, the token history, the small ones
    double pinned_host = 0;      // the conversation cache's host tier
    double host_plain = 0;       // plain (pageable) host memory the start takes besides: --ngram-ssd's page cache. It
                                 // comes out of the free RAM before the pinned memory, not out of the shared segment
    double snapshot_bytes = 0;   // one entry of the snapshot pool (pinned)
    double kv_gib = 0;           // asked: 0 = auto
    int snapshots = -1;          // asked: -1 = auto
    double kv_auto_max = kKvAutoMaxUnifiedGiB;   // the most an auto pool takes (a retry after an out-of-memory lowers
                                                 // it); beside the platform's own cap (kKvAutoMaxGiB off unified memory)
    int snapshots_auto_max = kSnapAutoMax;
    int slots = 0;               // the server's slots and context per slot: the auto snapshot pool (8 per slot) and on
    int context = 0;             // unified memory the auto KV pool's cap; 0: not known (64 snapshots, a 16 GiB cap)
    bool snap_stride = false;    // snapshots along long reads are on: the auto snapshot pool half as large again
};

struct PoolPlan {
    bool ok = false;
    std::string error;           // for people, with what to do; empty when ok
    double kv_gib = 0;           // the pool's size (as asked, or the auto choice)
    int kv_pages = 0;            // pages of page_cost bytes in kv_gib
    int snapshots = 0;
    bool kv_auto = false, snapshots_auto = false;
    double free_share = 0;       // the share's free bytes the block may take (less device_before); unified memory:
                                 // the free memory less device_before and the pinned memory at its usual size
    double device_bytes = 0;     // the block with the pool
    double device_need = 0;      // what the share must have free for it: the block, the graphs and the headroom
    double pinned_bytes = 0;     // pinned RAM with the snapshot pool
    double pinned_room = 0;      // what pinning may take: the free RAM, and the free part of the shared segment;
                                 // unified memory: the free memory less device_before and the block
    std::string why;             // one line for the log: what was chosen and why
    ShareAdvice advice;          // the share range for the default pools (the auto KV pool at its floor, at least
                                 // 32 snapshots), also when the plan fits
    std::string advice_text;     // share_advice_text of it: empty when the share fits
};

PoolPlan plan_pool(const SystemMemory& m, const PoolAsk& a);

// The machine as a start would find it once the server it replaces has stopped (--plan while a nibbler server
// listens on the same port: the Nibbler app's memory preview asks with the server loaded). That server's memory is
// free again: `device` its bytes in the share (Windows' Dedicated Usage of the process), `shared` the Windows RAM it
// maps for the GPU (Shared Usage: its pinned memory, and any of its block that spilled out of the share), which comes
// back as free RAM too, as does `ram`, the rest of its resident RAM. Unified memory: all three come out of the one
// pool. Never below zero in use, never more free RAM than there is; a figure that is not known (0) stays unknown.
SystemMemory without_server(const SystemMemory& m, uint64_t device, uint64_t shared, uint64_t ram = 0);

ShareAdvice share_advice(const SystemMemory& m, double device_need, double pinned_need);

// The sentence that says how to change the share in the NVIDIA app, with the numbers of `advice`; empty when the
// share fits already (max_gb at or above the share and min_gb at or below it).
std::string share_advice_text(const SystemMemory& m, const ShareAdvice& advice);

// Whether a start that failed with `error` ran out of memory, so the same start with smaller pools may succeed:
// a CUDA allocation or launch that found no memory, or the arena's placement check (the block spilled out of the
// share).
bool memory_failure(std::string_view error);

}  // namespace fp4::engine
