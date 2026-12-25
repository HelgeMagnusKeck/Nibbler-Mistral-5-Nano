// vq_moe.h - Flash's routed experts in the hVQ form of the Baekpica release (vq_gguf.h, docs/flash/README.md):
// the w1 and w2 products of an expert grouping (moe_prompt.h's MoeGroup, built by moe_group_build) on tensor cores.
//
//   W[r][8j + d] = gain[r] (C1[i1[r][j]][d] (+ C2[i2[r][j]][d]))
//
// A warp takes 16 weight rows of one expert column tile (up to 32 pairs): per 32-k block a lane decodes two codewords
// (rows g and g + 8, vector 4 b + t) from the layer's codebook in shared memory into its m16n8k16 A fragments (f16,
// exact for E4M3), so the k order inside the block is a permutation that the B fragments (the pairs' f16 rows) follow;
// FP32 accumulation, gain in the epilogue. A column's bits depend on its expert and its input row only, never on how
// many pairs share the tile, so decode steps and prompt chunks give the same values (design A1).
//
// The residual stage (GVR1, 8-bit indices into a 256-entry book) is optional per expert: on a version 2 layer an
// expert without residual pointers runs as R13 (a hot / cold split, --vq-hot).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/nano/dims.h"

namespace fp4::nano::k {

struct MoeGroup;   // moe_prompt.h

// One MoE layer's experts on the device. mats [kExperts][4]: w1, w2 (GVQ1 payloads from their 128-byte header on,
// 16-byte aligned), w1r, w2r (GVR1 payloads, or null).
struct VqLayer {
    const uint8_t* book;           // [8192][8] E4M3
    const uint8_t* rbook;          // [256][8] E4M3, or null: no expert of the layer has a residual
    const uint8_t* const* mats;    // device array
    bool tiled = false;            // every matrix of the layer went through vq_tile
    bool byvec = false;            // its w2 matrices went through vq_by_vector instead (tiled is set too; no residuals)
    // [kExperts][kVqRowGroups] on the device, or null: every w1 of the layer went through vq_pack_w1. Bit r of a word: row r of
    // the group's 16 is alive. The other rows have gain 0 and are not read.
    const uint16_t* live = nullptr;
};

// Load time: one matrix (w1 or w2) from the release's row-major order to the order the kernels read, in place on the
// device: per 16 weight rows, per 64 vectors, the rows' pieces one after the other, in each of low12, high1 and the
// residual indices. The same bytes and size, headers and gains untouched. w: the GVQ1 payload (null: skip), r: the GVR1
// payload (null: none); scratch: kVqTileScratch bytes, reused by the next call on the same stream.
inline constexpr size_t kVqTileScratch = 1ull * kLatent * kExpertHidden / 8 * 13 / 8;
cudaError_t vq_tile(bool w1, uint8_t* w, uint8_t* r, uint8_t* scratch, cudaStream_t s);
// Load time: a w2 matrix without a residual, in place, from the release's order (tiled: from vq_tile's) to all the rows'
// indices of one vector after the other. h is sparse: what a token's w2 needs is a third to two thirds of the vectors, and in
// this order each of them is a run of its own (vq_moe.cu w2v_kernel). Marks the header (kVqByVectorMark at byte
// kVqByVectorAt, inside the release's checksum), so that a region says which order it holds.
inline constexpr size_t kVqByVectorAt = 120;
inline constexpr uint32_t kVqByVectorMark = 0x43563256;
cudaError_t vq_by_vector(uint8_t* w2, bool tiled, uint8_t* scratch, cudaStream_t s);

// Load time: a tiled w1 without a residual, in place. In the first half of Flash's layers up to three quarters of an expert's
// hidden units are dead: their row of w1 has all but no gain (docs/flash/README.md). vq_live finds them on the host from the
// matrix's gains [kExpertHidden] f16 (below kVqDead of the 95th percentile: set to 0, the bit in live[kVqRowGroups] clear);
// vq_pack_w1 then moves, in every run of the tile order, the living rows' pieces to the front, so that they are read in one
// go and the rest not at all. Marks the header; a marked matrix has its zeros in place, vq_live gives the same bits again.
inline constexpr int kVqRowGroups = kExpertHidden / 16;
inline constexpr float kVqDead = 1e-3f;
inline constexpr size_t kVqPackedAt = 60;   // zero in every header of the release (the high half of a size)
inline constexpr uint32_t kVqPackedMark = 0x314B4356;
int vq_live(uint16_t* gains, bool packed, uint16_t* live);   // the number of dead rows
cudaError_t vq_pack_w1(uint8_t* w1, const uint16_t* live, uint8_t* scratch, cudaStream_t s);   // live: on the device

// h[slot][kExpertHidden] = f16(sqrelu(W1[e] x[pair / 10])) by the grouping's slots; x f16 rows [rows][kLatent].
// (a byvec layer: h in two E4M3 planes instead, in the same bytes: per 8 values the 8 rounded ones, then 8 times what is left of
// each over kVqHLo. The activation gives bf16 values, 8 significant bits: from 2^-7 on the two planes hold them exactly,
// below in steps of 2^-14. vq_h, on the host, reads value i of a pair.)
inline constexpr float kVqHLo = 1.f / 32;
inline float vq_h(const uint16_t* h, int i) {
    auto e4m3 = [](uint8_t b) {
        const int e = b >> 3 & 15, m = b & 7;
        const float v = e ? static_cast<float>(8 + m) * static_cast<float>(1 << e) / 1024.f : static_cast<float>(m) / 512.f;
        return b & 128 ? -v : v;
    };
    const auto* p = reinterpret_cast<const uint8_t*>(h) + 2 * (i & ~7) + (i & 7);
    return e4m3(p[0]) + e4m3(p[8]) * kVqHLo;
}
cudaError_t vq_w1(const VqLayer& L, const MoeGroup& g, int npairs, const uint16_t* x, uint16_t* h, cudaStream_t s);
// y[pair][kLatent] = W2[e] h[slot] (f32, by pair).
// trim (byvec layers only): the weakest vectors of h, as many as hold at most this part of a pair's energy sum h^2, are left out.
cudaError_t vq_w2(const VqLayer& L, const MoeGroup& g, int npairs, const uint16_t* h, float* y, cudaStream_t s, float trim = 0.f);
// The prompt form: y16[pair][kLatent] = bf16(W2[e] h[slot]), the value moe_combine16 reads (vq_w2's f32 rounded as
// moe_combine rounds it: the same bits).
cudaError_t vq_w2_16(const VqLayer& L, const MoeGroup& g, int npairs, const uint16_t* h, uint16_t* y16, cudaStream_t s, float trim = 0.f);
// The same products without the activation, for tests: v[slot][kExpertHidden] = W1[e] x[pair / 10] (f32).
cudaError_t vq_w1_raw(const VqLayer& L, const MoeGroup& g, int npairs, const uint16_t* x, float* v, cudaStream_t s);

// ---- The FP8 form, for prompt chunks (ForwardOptions::prompt_moe8): the same products on E4M3 inputs. The codebooks are
// E4M3, so a codeword goes into an FP8 product as it is, twice f16's work per instruction. Not decode's bits: x and h are
// rounded to E4M3 (4 significant bits), far below what the hVQ weights themselves are off by.
bool vq_has8(const VqLayer& L);           // layers in tile order without residuals
inline constexpr float kVqH8Unit = 1.f;   // h's unit: relu(16 tanh(.))^2 < 256 lies inside E4M3's 448
// x and h lie packed: groups of 8 of an expert's columns, in the order the product reads (vq_moe.cu pack_at), vq_pack8_bytes
// for npairs columns of K values.
size_t vq_pack8_bytes(int npairs, int K);
// x f32 rows [npairs / 10][kLatent] -> xq (as many rows of E4M3, scratch), xu a power of two per row with x = xq xu, xp the
// rows packed by the grouping's columns (K = kLatent).
cudaError_t vq_x8(const float* x, const MoeGroup& g, int npairs, uint8_t* xq, float* xu, uint8_t* xp, cudaStream_t s);
// h8 = E4M3(sqrelu(W1[e] x)), packed (K = kExpertHidden); y16 [pair][kLatent] = bf16(W2[e] h8).
cudaError_t vq_w1_8(const VqLayer& L, const MoeGroup& g, int npairs, const uint8_t* xp, const float* xu, uint8_t* h8, cudaStream_t s);
cudaError_t vq_w2_8(const VqLayer& L, const MoeGroup& g, int npairs, const uint8_t* h8, uint16_t* y16, cudaStream_t s);

// The kernels' form on layers in the release's order (the same bits; vq_moe.cu): 0 = the reference, 1 = the default.
// Tiled layers have one form. The start's choice: NIBBLER_NANO_VQ, read once; vq_set_form(-1) goes back to it. For A B
// runs: a graph keeps the launches it captured.
void vq_set_form(int f);
int vq_form();

}  // namespace fp4::nano::k
