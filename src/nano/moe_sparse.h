// moe_sparse.h - option moe_sparse: the routed experts' w2 products read only the hidden units their pairs use. The
// squared ReLU leaves about 88 % of an expert's 4,096 hidden values exactly zero, so a pair needs about 12 % of w2's
// columns. For that w2 is stored unit-major (each hidden unit's 768 output codes contiguous) instead of kern/prod's
// fragment order: one copy, re-laid at load. w1 keeps fragment order and its tensor-core products.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "src/nano/moe_decode.h"

namespace fp4::nano::k {

struct MoeGroup;   // moe_prompt.h

// Unit-major w2 of one expert in its w2 slots (the same bytes, permuted; the scale slot's first half used):
//   codes  [4096 units][384 bytes]: unit j, output r in byte j 384 + r / 2 (r even: low nibble)
//   scales [128 blocks][768]: E4M3 of units 32 b .. 32 b + 31 for output r at b 768 + r (MXFP4's scale per 32 values,
//          which the NVFP4 conversion wrote into both of its 16-value blocks)
// Value of (r, j): e2m1 x e4m3 x scale2 (scale2 as before), exactly the fragment-order value.
// In place for experts [0, n): w2 codes at codes + e kExpertCodes + kExpertMatCodes, scales likewise. `scratch` holds
// `batch` w2 matrices (codes, then scales: batch x (kExpertMatCodes + kExpertMatScales) bytes). scales nullptr
// (expert_s2, whose loader writes the 2-bit form straight from the E8M0 bytes): the codes only. ctab (experts_host,
// lever 58; scales nullptr): device [n], expert e's codes at ctab[e] instead (codes unused).
cudaError_t experts_w2_to_units(uint8_t* codes, uint8_t* scales, int n, uint8_t* scratch, int batch, cudaStream_t s,
                                uint8_t* const* ctab = nullptr);
// The dead-unit mask of experts [0, n) after experts_w2_to_units: alive[e][kExpertAliveWords] (dims.h), bit u of word w
// set when unit 32 w + u has a w2 code with a non-zero E2M1 magnitude. Every w2 value is code x scale x scale2 with
// powers of two for the scales, so a unit without one adds exactly 0 to every output (2.17 % of this checkpoint's
// units, 18 % in MoE layer 0; none has an all-zero w1 row).
cudaError_t experts_alive_mask(const uint8_t* codes, int n, uint32_t* alive, cudaStream_t s, const uint8_t* const* ctab = nullptr);

// w2 products of every pair of the grouping (after moe_group_build on the same stream; h f16 [slots][4096] by the
// grouping's slot), reading only the hidden units with a non-zero h in one of an item's pairs. The sum per output:
// the units in 32-blocks b = c mod 8 form chain c (ascending unit, f32 fma; zero values skipped: they add nothing),
// the 8 chains meet in the tree ((0+1)+(2+3))+((4+5)+(6+7)), times scale2 (a power of two: before or after the tree,
// the same bits). A pair's value depends on its own h alone.
// npairs: the step's pairs (all of the grouping's slots).
// Decode: parts[pair][8][768] = scale2 x chain c (form 1: a CTA item per slot and chain), then experts_w2_parts_sum.
cudaError_t experts_w2_sparse_parts(const ExpertSet& e, const MoeGroup& g, int npairs, const uint16_t* h, float* parts, cudaStream_t s);
// The decode kernel's form (the same bits): 0 = the first kernel (an item per 32-pair column tile and chain, 4 pairs at a
// time, walking the mask bits, f32 weights), 1 = an item per slot and chain, a unit list, f16 weights and FHFMA (the
// default; NIBBLER_NANO_W2DEC=0, read once, for the first).
// set_form(-1) goes back to the start's choice. For A B runs: a graph keeps the launches it captured.
void experts_w2_set_form(int f);
int experts_w2_form();
// y[pair][768] (f32) = the tree of the parts, for pairs [0, npairs).
cudaError_t experts_w2_parts_sum(const float* parts, float* y, int npairs, cudaStream_t s);
// The placement queries of both decode kernels (kern/prod place.cuh, NIBBLER_PLACE_SPARSE), outside any graph capture.
void experts_w2_place_warm();
// Prompt chunks: y16[pair][768] = bf16 of every pair's w2 product as dense f16 tensor-core tiles over the unit-major
// layout (a chunk's tiles use most units; not decode's bits: the mma's sum order).
cudaError_t experts_w2_units16(const ExpertSet& e, const MoeGroup& g, int max_tiles, const uint16_t* h, uint16_t* y16, cudaStream_t s);
// Prompt chunks with prompt_moe4: the same products on A4 rows of h (moe_prompt.h experts_w1_grouped_a4q: hq [slot]
// [kA4H], unit kA4UnitH) on kind::mxf4nvf4, the nibbles transposed from the unit-major codes in registers. The mma
// sequence of experts_grouped_fused_a4's w2 jobs, so its sums (not decode's), on column tiles of 128
// pairs (levers 58, 102).
cudaError_t experts_w2_units_a4(const ExpertSet& e, const MoeGroup& g, int npairs, const uint8_t* hq, uint16_t* y16, cudaStream_t s);

}  // namespace fp4::nano::k
