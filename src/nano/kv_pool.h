// kv_pool.h - the attention caches as one pool shared by all slots (levers 20 / 33, option kv_pool): each cache keeps
// its layout [layers][slots][context] rows, but as reserved addresses only; physical chunks taken at start are mapped
// under a slot's rows as it grows and go back to the pool when the engine gives them up, so a long request takes what
// short ones leave. kern/dsa's kernels and the captured graphs see the same addresses as with fixed regions, so every
// value has the same bits (README "One cache pool shared by all slots").
#pragma once

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "src/gpu/result.h"

namespace fp4::nano {

class KvPool {
public:
    // The pool's unit: one physical allocation, mapped under one place of one cache. 2 MiB is this GPU's granularity
    // (lab/kvpool); the start's plan counts in it without asking the driver (plan_start makes no CUDA call), and create
    // refuses a device whose granularity does not divide it.
    static constexpr size_t kChunk = size_t{2} << 20;
    static constexpr int kArrays = 3;   // K|V rows, indexer key codes, indexer key scales

    struct Layout {
        std::array<size_t, kArrays> row_bytes{};   // bytes per row of each cache
        int layers = 0;                            // attention layers (the MTP head's included)
        int slots = 0;
        int context = 0;                           // rows per slot and layer (the most one request can hold)
    };
    // Chunks a slot holding `positions` rows maps, alone in the pool (shared chunks counted once).
    static size_t chunks_for(const Layout& L, int positions);
    // The most rows one slot can hold in `chunks` chunks (0 .. context).
    static int capacity(const Layout& L, size_t chunks);

    // Reserves the addresses of the three caches and creates `chunks` physical chunks (zeroed at their first map, on
    // stream s, before anything the caller queues after the grow). Fails where the driver has no virtual memory
    // management or the memory is not there.
    static Result<std::unique_ptr<KvPool>> create(const Layout& L, size_t chunks, cudaStream_t s);
    ~KvPool();   // nothing on the GPU may use the caches any more
    KvPool(const KvPool&) = delete;
    KvPool& operator=(const KvPool&) = delete;

    uint8_t* base(int a) const noexcept { return reinterpret_cast<uint8_t*>(va_[static_cast<size_t>(a)]); }
    const Layout& layout() const noexcept { return L_; }
    int extent(int slot) const noexcept { return ext_[static_cast<size_t>(slot)]; }   // rows 0 .. extent - 1 have memory
    size_t chunks() const noexcept { return handles_.size(); }
    size_t free_chunks() const noexcept { return free_.size(); }
    // Chunks a grow of `slot` to `positions` rows would take from the pool now (0 when it holds them).
    size_t grow_chunks(int slot, int positions) const;
    // Chunks mapped under the slot's rows (a chunk it shares with another slot counted too: at most what a shrink to 0
    // gives back).
    size_t held_chunks(int slot) const;
    // Maps memory under rows 0 .. positions - 1 of `slot` in every cache (positions <= context). false: the pool has too
    // few free chunks (nothing changed); an error: the driver refused (nothing changed either).
    Result<bool> grow(int slot, int positions);
    // Gives the chunks under rows positions .. extent - 1 of `slot` back to the pool (those another slot's rows share
    // stay). The caller makes sure no queued GPU work still reads or writes them.
    Result<void> shrink(int slot, int positions);

private:
    KvPool() = default;
    // chunk range [c0, c1) of cache a under `positions` rows of (layer, slot); empty when positions is 0
    void range(int a, int layer, int slot, int positions, size_t& c0, size_t& c1) const;
    Result<void> map_run(int a, size_t c0, size_t n);   // chunks c0 .. c0 + n - 1 of cache a, handles already chosen
    void unmap_one(int a, size_t c);

    Layout L_;
    cudaStream_t s_ = nullptr;
    std::array<unsigned long long, kArrays> va_{};       // CUdeviceptr of each cache's reservation
    std::array<size_t, kArrays> va_bytes_{};
    std::array<std::vector<uint32_t>, kArrays> ref_;     // per chunk of each cache: the (layer, slot) places on it
    std::array<std::vector<int32_t>, kArrays> at_;       // per chunk: the physical chunk mapped there, -1 none
    std::vector<unsigned long long> handles_;            // CUmemGenericAllocationHandle of every physical chunk
    std::vector<uint8_t> zeroed_;                        // written once (its first map zeroes it)
    std::vector<int32_t> free_;                          // physical chunks not mapped anywhere
    std::vector<int> ext_;                               // per slot
};

}  // namespace fp4::nano
