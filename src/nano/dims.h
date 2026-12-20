// dims.h - Mistral 5 Nano's sizes as compile-time constants (docs/nano/00 section 2). The kernels are built for
// them; config.cpp refuses a params.json with other values. Plain constants: included by host C++ and CUDA alike.
#pragma once

namespace fp4::nano {

inline constexpr int kDim = 3072;              // hidden width, one stream
inline constexpr int kStreams = 3;             // wide residual streams
inline constexpr int kSublayers = 72;
inline constexpr int kBlocks = 40;
inline constexpr int kVocab = 262144;
inline constexpr double kMaxForget = 0.1;
inline constexpr double kClamp = 16.0;         // relu(16 tanh(x / 16))^2
inline constexpr float kNormEps = 1e-5f;

// DSA (03): 16 query heads, one KV head, all 256 wide, no positions.
inline constexpr int kHeads = 16;
inline constexpr int kHeadDim = 256;
inline constexpr int kDsaIn = kHeads * kHeadDim + 2 * kHeadDim;   // 4608: q | k | v rows of the fused input product
inline constexpr int kTopK = 2048;             // the indexer keeps everything up to here (03 4.4)
inline constexpr int kIdxHeads = 4;            // lightning indexer heads (03 4.2)
inline constexpr int kIdxDim = 128;            // their width
inline constexpr int kDsaLayers = 8;

// GDP (02): 24 heads, DK 128, DV 64, 3 updates per token.
inline constexpr int kGdpHeads = 24;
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
inline constexpr int kGdpLayers = 32;

// MoE (04).
inline constexpr int kExperts = 512;
inline constexpr int kExpertsPerToken = 10;
inline constexpr int kLatent = 768;
inline constexpr int kExpertHidden = 4096;
inline constexpr int kMoeLayers = 28;
inline constexpr float kRoutedScale = 3.16f;

// Dense FFN (05).
inline constexpr int kDenseHidden = 12288;

// Routed expert matrices after load (NVFP4 in fragment order): per expert w1 (4096 x 768) then w2 (768 x 4096).
inline constexpr unsigned long long kExpertMatCodes = 1ull * kExpertHidden * kLatent / 2;    // 1,572,864
inline constexpr unsigned long long kExpertMatScales = 1ull * kExpertHidden * kLatent / 16;  // 196,608 (E4M3)
inline constexpr unsigned long long kExpertMatMx = 1ull * kExpertHidden * kLatent / 32;      // 98,304 (E8M0 as shipped)
inline constexpr unsigned long long kExpertCodes = 2 * kExpertMatCodes;
inline constexpr unsigned long long kExpertScales = 2 * kExpertMatScales;

}  // namespace fp4::nano
