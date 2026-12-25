// dims.h - the Mistral 5 model's sizes as compile-time constants (docs/nano/00 section 2; profile.h: Nano, or Flash
// with FP4_FLASH). The kernels are built for them; config.cpp refuses a params.json with other values. Plain
// constants: included by host C++ and CUDA alike.
#pragma once

#include "src/nano/profile.h"

namespace fp4::nano {

inline constexpr int kDim = profile::kDim;     // hidden width, one stream
inline constexpr int kStreams = 3;             // wide residual streams
inline constexpr int kSublayers = profile::kSublayers;
inline constexpr int kBlocks = profile::kBlocks;
inline constexpr int kVocab = 262144;
inline constexpr double kMaxForget = 0.1;
inline constexpr double kClamp = 16.0;         // relu(16 tanh(x / 16))^2
inline constexpr float kNormEps = 1e-5f;

// DSA (03): 16 (Flash 32) query heads, one KV head, all 256 wide, no positions.
inline constexpr int kHeads = profile::kDsaHeads;
inline constexpr int kHeadDim = 256;
inline constexpr int kDsaIn = kHeads * kHeadDim + 2 * kHeadDim;   // 4608 (Flash 8704): q | k | v rows of the fused input product
inline constexpr int kTopK = 2048;             // the indexer keeps everything up to here (03 4.4)
inline constexpr int kIdxHeads = profile::kDsaIdxHeads;   // lightning indexer heads (03 4.2)
inline constexpr int kIdxDim = 128;            // their width
inline constexpr int kDsaLayers = profile::kDsaLayers;

// GDP (02): 24 (Flash 40) heads, DK 128, DV 64, 3 updates per token.
inline constexpr int kGdpHeads = profile::kGdpHeads;
inline constexpr int kGdpDk = 128;
inline constexpr int kGdpDv = 64;
inline constexpr int kGdpUpdates = 3;
inline constexpr int kGdpQ = kGdpHeads * kGdpDk;                      // 3072
inline constexpr int kGdpK = kGdpHeads * kGdpUpdates * kGdpDk;        // 9216
inline constexpr int kGdpV = kGdpHeads * kGdpUpdates * kGdpDv;        // 4608
inline constexpr int kGdpConvCh = kGdpQ + kGdpK + kGdpV;              // 16896
inline constexpr int kGdpGate = kGdpHeads * kGdpDv;                   // 1536
// The fused input product's rows: wq | wk | wv | wo_gate | w_decay | w_beta (the loader places them back to back).
inline constexpr int kGdpInZ = kGdpConvCh;                            // 16896
inline constexpr int kGdpInA = kGdpInZ + kGdpGate;                    // 18432
inline constexpr int kGdpInB = kGdpInA + kGdpHeads;                   // 18456
inline constexpr int kGdpIn = kGdpInB + kGdpHeads * kGdpUpdates;      // 18528
inline constexpr int kGdpLayers = profile::kGdpLayers;

// MoE (04).
inline constexpr int kExperts = profile::kExperts;
inline constexpr int kExpertsPerToken = profile::kExpertsPerToken;
inline constexpr int kLatent = profile::kLatent;
inline constexpr int kExpertHidden = profile::kExpertHidden;
inline constexpr int kMoeLayers = profile::kMoeLayers;
inline constexpr float kRoutedScale = 3.16f;

// Dense FFN (05).
inline constexpr int kDenseHidden = profile::kDenseHidden;

// Routed expert matrices after load (NVFP4 in fragment order): per expert w1 (hidden x latent) then w2 (latent x hidden).
inline constexpr unsigned long long kExpertMatCodes = 1ull * kExpertHidden * kLatent / 2;    // 1,572,864
inline constexpr unsigned long long kExpertMatScales = 1ull * kExpertHidden * kLatent / 16;  // 196,608 (E4M3)
inline constexpr unsigned long long kExpertMatMx = 1ull * kExpertHidden * kLatent / 32;      // 98,304 (E8M0 as shipped)
inline constexpr unsigned long long kExpertCodes = 2 * kExpertMatCodes;
inline constexpr unsigned long long kExpertScales = 2 * kExpertMatScales;
// The dead-unit mask (moe_sparse; weights.h MoeW::alive): per expert 128 words, bit u of word w = hidden unit 32 w + u
// has a non-zero w2 code.
inline constexpr int kExpertAliveWords = kExpertHidden / 32;

// Option expert_s2 (lever 61, expert.h experts_to_s2; with moe_sparse only): the experts' scales as 2-bit steps over a
// base per row instead of E4M3 bytes. Every block's scale is today's E4M3 power of two (2^rel under scale2, rel in
// [-9, 8]); E = rel + 15 is its f16 exponent field.
//   w1 (fragment order, kern/prod kNVFP4S2): per 16-row tile 112 bytes: quad q (steps 4q .. 4q + 3) of group g
//      (rows g, g + 8) is the word at 32 q + 4 g, byte j = step 4q + j: bits 0-1 row g block 2s, 2-3 row g block 2s + 1,
//      4-5 row g + 8 block 2s, 6-7 row g + 8 block 2s + 1 (blocks of 32), step = rel - base; then at 96 + 2 g the bytes
//      {E base of row g, E base of row g + 8}.
//   w2 (unit-major, moe_sparse): chain c (blocks b = c mod 8, chain block i = b / 8), thread li (outputs 8 li .. + 7):
//      bases at 8 (96 c + li): 8 bytes, E base of output 8 li + k in byte k (over the chain's 16 blocks); steps at
//      6,144 + 32 (96 c + li): chain block i's 16 bits at bits 16 (i & 1) of word i / 2: output 8 li + 2b in bits
//      2b, output 8 li + 2b + 1 in bits 8 + 2b (so one byte permute puts an f16x2 pair's steps 16 bits apart).
//      A thread whose 8 outputs do not all fit 2-bit steps (span > 3) has the bases {0xFF, 0, 0, 0, index} instead and
//      its E4M3 bytes as before in the escape table: entry index, [16 chain blocks][8 outputs].
inline constexpr unsigned long long kS2W1Tile = 16 + kLatent / 8;                                  // 112
inline constexpr unsigned long long kS2W1 = kExpertHidden / 16 * kS2W1Tile;                        // 28,672
inline constexpr unsigned long long kS2W2Bases = 8ull * (kLatent / 8) * 8;                         // 6,144
inline constexpr unsigned long long kS2W2 = kS2W2Bases + 8ull * (kLatent / 8) * 32;                // 30,720
inline constexpr unsigned long long kExpertS2 = kS2W1 + kS2W2;                                     // 59,392 per expert
inline constexpr unsigned long long kS2EscBytes = 16 * 8;                                          // one escape entry
inline constexpr unsigned kS2EscMax = 32768;   // escape entries (measured: 6,593 (row, chain) spans over 3 in all)

}  // namespace fp4::nano
