// expert_cache.h - the expert cache of a graphics card whose memory does not hold the model's routed experts (lever 60,
// an RTX 5090): option experts_cache on top of experts_host. The host experts' codes stay in pinned mapped host memory
// (the master); the card holds `places` copies of the ones in use. After a layer's pairs are grouped, bring() looks up
// its experts on the device, gives the missing ones the places of the experts used least of late, copies their codes in
// and points the codes table (ExpertSet::ctab) at the copies. The expert kernels read the table as with experts_host
// alone: the same kernels on the same codes, the same bits. All of it runs on the routed branch's own stream between
// the grouping and the products, so no kernel ever reads a place while it is written, and no step waits for the host.
//
// The order (tools/nano/expert_cache_sim.py): a use weighs half as much every kHalf looks (expert_cache.cu, 16 steps of
// the whole model), and the least sum of an expert's uses leaves first. Kept as one number an expert, its stamp: the
// look at which a single use would weigh now what all its uses weigh together. Few steps apart that is least recently
// used; with several slots it brings 7-12 % fewer.
// Plain types: included by host C++ and CUDA.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/nano/dims.h"
#include "src/nano/moe_prompt.h"

namespace fp4::nano::k {

struct ExpertFetch {
    const uint8_t* src;
    uint8_t* dst;
};

// Counted on the device since the start (or stats()'s last reset): passes of written rows and prompt chunks apart.
struct ExpertCacheCounts {
    unsigned long long used[2] = {};       // [prompt chunk] distinct host experts the passes used
    unsigned long long brought[2] = {};    // of them copied into a place
    unsigned long long in_place[2] = {};   // of them read from host memory: no place was free of this layer's own experts
};

struct ExpertCacheState {
    uint32_t now;         // looks so far (one per layer and pass): the clock of the stamps
    int32_t n;            // the current look's copies, list[0 .. n)
    ExpertCacheCounts c;
};

// Device addresses; places == 0: no cache.
struct ExpertCache {
    int places = 0, experts = 0;
    const uint8_t** ctab = nullptr;         // [experts] the codes table the kernels read
    const uint8_t* const* home = nullptr;   // [experts] a host expert's codes in host memory; nullptr: it lives in the share
    int32_t* place = nullptr;               // [experts] its place, -1: none
    int32_t* owner = nullptr;               // [places] the expert in it, -1: empty
    uint32_t* stamp = nullptr;              // [experts] its place in the order (above), kept when it is pushed out;
                                            // kExpertCacheLow: the first to go
    ExpertFetch* list = nullptr;            // [kExperts]
    ExpertCacheState* state = nullptr;
    uint8_t* mem = nullptr;                 // [places][kExpertCodes]
};
inline constexpr uint32_t kExpertCacheLow = 0;

// The bytes of everything but `mem`, and the view laid over them (base 256-byte aligned).
size_t expert_cache_table_bytes(int experts, int places);
ExpertCache expert_cache_view(void* tables, uint8_t* mem, int experts, int places, uint8_t* const* ctab);
// Empty places, the counts at 0; home from the codes table as loaded: the experts whose codes lie in
// [host_lo, host_lo + host_bytes).
cudaError_t expert_cache_reset(const ExpertCache& c, const uint8_t* host_lo, size_t host_bytes, cudaStream_t s);
// After the grouping g of one layer's pairs, before its expert products, on the same stream. first: the layer's expert 0
// in the table. prompt: the pass is a prompt chunk. Its experts then leave the order alone and what it brings is the
// first to go: a chunk uses most of every layer's experts once, which would push out what the replies use.
cudaError_t expert_cache_bring(const ExpertCache& c, const MoeGroup& g, int first, bool prompt, cudaStream_t s);

}  // namespace fp4::nano::k
