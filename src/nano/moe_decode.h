// moe_decode.h - the routed experts of decode rows without the host: one launch for the w1 products with the expert
// ids read on the device from the router's output and the squared ReLU in the epilogue (f16 rows for w2), one launch
// for the w2 products. Built on kern/prod's device loop (prod_core.cuh) with each matrix's K-plan, so every value has
// the bits of kern::prod_rows on that expert alone (design A1). Two forms with the same values: grouped (the step's
// (row, rank) pairs grouped by expert first, moe_prompt.h's moe_group_build, so each expert's weights are read once per
// step for all the rows that chose it) and per pair (each pair reads its expert's weights; kept for comparison).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "src/nano/dims.h"

namespace fp4::nano::k {

// One MoE layer's routed experts as loaded (weights.h MoeW): expert e's w1 codes at codes + e kExpertCodes, w2 at
// + kExpertMatCodes; scales likewise; scale2 [512][2] (w1, w2) on the device. s2 (option expert_s2, dims.h
// kExpertS2): the scales in the 2-bit form at scales + e kExpertS2 and the escape table esc; then only the forms of
// moe_sparse read them (grouped w1, the sparse and unit-major w2), the others refuse with cudaErrorInvalidValue.
struct ExpertSet {
    const uint8_t* codes;
    const uint8_t* scales;
    const float* scale2;
    int w1_chains, w2_chains;
    bool s2 = false;
    const uint8_t* esc = nullptr;
    // moe_sparse's dead-unit mask (moe_sparse.h experts_alive_mask; [512][kExpertAliveWords] of this layer) or nullptr:
    // the grouped w1 writes h = 0 for a dead unit, whose w2 column is all zero, so sparse w2 never lists it (exact: a term
    // of +-0 adds nothing to its f32 sums)
    const uint32_t* alive = nullptr;
    // experts_host (lever 58, weights.h PlanOptions::experts_host): per expert of the layer the address of its codes
    // (kExpertCodes bytes, w1 then w2), in the GPU share or in pinned mapped host memory, device [512]; codes is then
    // unused. nullptr: expert e's codes at codes + e kExpertCodes. moe_mk refuses a set with a table.
    const uint8_t* const* ctab = nullptr;
};

#ifdef __CUDACC__
// Expert e's codes: the table's address with experts_host, else the slot order (a uniform branch on the set).
__device__ __forceinline__ const uint8_t* expert_codes(const uint8_t* codes, const uint8_t* const* ctab, int e) {
    return ctab ? reinterpret_cast<const uint8_t*>(__ldg(reinterpret_cast<const unsigned long long*>(ctab) + e))
                : codes + static_cast<size_t>(e) * kExpertCodes;
}
#endif

struct MoeGroup;   // moe_prompt.h

// Grouped, after moe_group_build(ids, npairs, g) on the same stream (npairs = 10 x the step's rows). A row's 10 experts
// are distinct, so an expert has at most npairs / 10 pairs: an item (16 weight rows of one expert) takes all of them
// up to 32, more go to the grouping's next column tile. The device reads how many column tiles there are; the grid is
// sized for npairs of them, at most 16 times the CTAs resident at once (each group strides over the items).
// h[slot][4096] = f16(sqrelu(W1[e] x[pair / 10])) by the grouping's slot (spair[slot] = pair); x f16 rows [rows][768].
cudaError_t experts_w1_dec(const ExpertSet& e, const MoeGroup& g, int npairs, const uint16_t* x, uint16_t* h, cudaStream_t s);
// y[pair][768] = W2[e] h[slot] (f32, by pair).
cudaError_t experts_w2_dec(const ExpertSet& e, const MoeGroup& g, int npairs, const uint16_t* h, float* y, cudaStream_t s);

// Per pair. a16[p][4096] = f16(sqrelu(W1[ids[p]] x[p / 10])) for p < npairs; x f16 rows [npairs / 10][768]; ids device.
cudaError_t experts_w1(const ExpertSet& e, const int32_t* ids, int npairs, const uint16_t* x, uint16_t* a16, cudaStream_t s);
// y[p][768] = W2[ids[p]] a16[p] (f32).
cudaError_t experts_w2(const ExpertSet& e, const int32_t* ids, int npairs, const uint16_t* a16, float* y, cudaStream_t s);

}  // namespace fp4::nano::k
