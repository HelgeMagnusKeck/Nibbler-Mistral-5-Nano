// kv_pool.h - the attention caches as one pool shared by all slots (levers 20 / 33, option kv_pool): each cache keeps
// its layout [layers][slots][context] rows, but as reserved addresses only; physical chunks taken at start are mapped
// under a slot's rows as it grows and go back to the pool when the engine gives them up, so a long request takes what
// short ones leave. kern/dsa's kernels and the captured graphs see the same addresses as with fixed regions, so every
// value has the same bits (README "One cache pool shared by all slots"). A place can start as another one's beginning:
// the chunks under those rows are mapped at both (lever 31, README "Conversations shared by all slots").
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

// A fork: an empty place that starts with rows 0 .. rows - 1 of another. Chunks that hold only rows below rows - 1
// are mapped at both; the caller copies the rest (from byte KvPool::shared_bytes(a, rows) of each layer's rows on).
// (Outside KvPool: GCC takes no `From from = {}` in the class of a nested struct with default values.)
struct KvFrom {
    int place = -1;
    int rows = 0;
};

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
        int places = 0;                            // one per slot, and with shelves (lever 31) one per shelf
        int context = 0;                           // rows per place and layer (the most one request can hold)
        int stride = 0;                            // rows from one place to the next (at least context)
    };
    // The smallest stride of at least `context` rows with which the K|V and the key rows of every place start on a chunk,
    // so places can share chunks (the scales, 4 bytes a row, would take 524,288 rows: they are copied instead).
    static int shared_stride(const Layout& L);
    // Chunks a place holding `positions` rows maps, alone in the pool (shared chunks counted once).
    static size_t chunks_for(const Layout& L, int positions);
    // The most rows one place can hold in `chunks` chunks (0 .. context).
    static int capacity(const Layout& L, size_t chunks);
    using From = KvFrom;
    // Leading bytes of each layer's rows in cache a that a fork of `rows` rows maps with its source.
    size_t shared_bytes(int a, int rows) const;

    // Reserves the addresses of the three caches and creates `chunks` physical chunks (zeroed at their first map, on
    // stream s, before anything the caller queues after the grow). Fails where the driver has no virtual memory
    // management or the memory is not there.
    static Result<std::unique_ptr<KvPool>> create(const Layout& L, size_t chunks, cudaStream_t s);
    ~KvPool();   // nothing on the GPU may use the caches any more
    KvPool(const KvPool&) = delete;
    KvPool& operator=(const KvPool&) = delete;

    uint8_t* base(int a) const noexcept { return reinterpret_cast<uint8_t*>(va_[static_cast<size_t>(a)]); }
    const Layout& layout() const noexcept { return L_; }
    int extent(int place) const noexcept { return ext_[static_cast<size_t>(place)]; }   // rows 0 .. extent - 1 have memory
    size_t chunks() const noexcept { return handles_.size(); }
    size_t free_chunks() const noexcept { return free_.size(); }
    size_t shared_chunks() const;   // mapped at more than one place: chunks a pool without sharing would need more
    // Chunks a grow of `place` to `positions` rows would take from the pool now (0 when it holds them).
    size_t grow_chunks(int place, int positions, From from = {}) const;
    // Chunks the pool would have more of were these places empty.
    size_t gain(std::span<const int> places) const;
    // Whether every chunk with a row of `place` from `row` on is mapped there alone: what a pass may write.
    bool own_from(int place, int row) const;
    // Whether every chunk of `dst` that another place shares is the chunk `src` has there: what copy() leaves alone.
    bool same_shared(int src, int dst) const;
    // Leading bytes of (layer, dst)'s rows in cache a whose chunks are those of (layer, src).
    size_t same_bytes(int a, int layer, int src, int dst) const;
    // Maps memory under rows 0 .. positions - 1 of `place` in every cache (positions <= context); with `from`, of an
    // empty place, as a fork. false: the pool has too few free chunks (nothing changed); an error: the driver refused
    // (nothing changed either).
    Result<bool> grow(int place, int positions, From from = {});
    // Gives the chunks under rows positions .. extent - 1 of `place` back to the pool (those another place's rows share
    // stay). The caller makes sure no queued GPU work still reads or writes them.
    Result<void> shrink(int place, int positions);

private:
    KvPool() = default;
    // chunk range [c0, c1) of cache a under `positions` rows of (layer, place); empty when positions is 0
    void range(int a, int layer, int place, int positions, size_t& c0, size_t& c1) const;
    Result<void> map_run(int a, size_t c0, size_t n);   // chunks c0 .. c0 + n - 1 of cache a, handles already chosen
    void unmap_one(int a, size_t c);
    void give_back(int a, size_t c);   // the physical chunk at c, not mapped there (any more): free when nobody has it
    // the physical chunk a fork maps at chunk c of (layer, place) in cache a, -1: one of its own
    int32_t from_chunk(int a, int layer, int place, size_t c, From from) const;

    Layout L_;
    cudaStream_t s_ = nullptr;
    std::array<unsigned long long, kArrays> va_{};       // CUdeviceptr of each cache's reservation
    std::array<size_t, kArrays> va_bytes_{};
    std::array<std::vector<uint32_t>, kArrays> ref_;     // per chunk of each cache: the (layer, place) rows on it
    std::array<std::vector<int32_t>, kArrays> at_;       // per chunk: the physical chunk mapped there, -1 none
    std::vector<unsigned long long> handles_;            // CUmemGenericAllocationHandle of every physical chunk
    std::vector<uint8_t> zeroed_;                        // written once (its first map zeroes it)
    std::vector<uint32_t> uses_;                         // per physical chunk: the addresses it is mapped at
    std::vector<int32_t> free_;                          // physical chunks not mapped anywhere
    std::vector<int> ext_;                               // per place
};

}  // namespace fp4::nano
