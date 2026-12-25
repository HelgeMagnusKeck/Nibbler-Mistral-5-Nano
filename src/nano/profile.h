// profile.h - the model the Mistral 5 core is built for, chosen when the build is configured: Mistral 5 Nano 95B-A7B
// (default) or, with -DNIBBLER_FLASH=ON (FP4_FLASH=1), Mistral 5 Flash 422B-A24B (NemoChonk-Flash, docs/flash/README.md).
// The two share the architecture; they differ in sizes and in three details named below. Everything here is a
// compile-time constant: the kernels are built for one model, config.cpp refuses a params.json of the other.
// Plain constants: included by host C++ and CUDA alike.
#pragma once

#ifndef FP4_FLASH
#define FP4_FLASH 0
#endif

namespace fp4::profile {

inline constexpr bool kFlash = FP4_FLASH != 0;

inline constexpr int kDim = kFlash ? 5632 : 3072;          // hidden width, one stream
inline constexpr int kSublayers = kFlash ? 92 : 72;        // hybrid_layer_pattern letters
inline constexpr int kBlocks = kFlash ? 52 : 40;           // mixer blocks (GDP + DSA)
inline constexpr int kVocab = 262144;

// DSA: query heads of 256, one KV head; the lightning indexer.
inline constexpr int kDsaHeads = kFlash ? 32 : 16;
inline constexpr int kDsaIdxHeads = kFlash ? 8 : 4;
inline constexpr int kDsaLayers = kFlash ? 12 : 8;

// GDP: heads of K 128, V 64, 3 updates (the head itself is the same).
inline constexpr int kGdpHeads = kFlash ? 40 : 24;
inline constexpr int kGdpLayers = kFlash ? 40 : 32;
// gdp.decay.lower_bound: Flash clamps the log decay from below (clamp_min(-exp(A_log) softplus(..), -20)); Nano does
// not (-inf: fmaxf leaves every value as it is).
inline constexpr float kGdpLogDecayFloor = kFlash ? -20.0f : -__builtin_huge_valf();

// MoE: 512 experts, top 10, the latent and the expert's hidden width.
inline constexpr int kExperts = 512;
inline constexpr int kExpertsPerToken = 10;
inline constexpr int kLatent = kFlash ? 1536 : 768;
inline constexpr int kExpertHidden = kFlash ? 7168 : 4096;
inline constexpr int kMoeLayers = kFlash ? 36 : 28;
// moe.router_bias_space: Nano adds router_biases to the sigmoid scores before the top-10 ("score"), Flash to the
// logits ("logit"); the weights are the sigmoid of the logits either way.
inline constexpr bool kRouterBiasOnLogits = kFlash;

// Dense FFN.
inline constexpr int kDenseHidden = kFlash ? 22528 : 12288;
inline constexpr int kDenseLayers = 4;

// MTP head: Nano's routed branch reads shortcut_moe_pre_norm(block input) (mtp.shortcut_moe); Flash's has no
// shortcut and routes from ffn_norm(x + attention), the shared expert's input.
inline constexpr bool kMtpShortcut = !kFlash;

// What the engine assumes a decode round costs until it has measured it (engine.cpp): a round without rows and each of
// its rows (Flash: 10 hVQ experts in 36 layers), one MTP draft pass. Flash: measured, nano_rows 1 / 2 / 4 rows 46.4 / 51.6 / 60.3 ms.
inline constexpr double kRoundBaseMs = kFlash ? 42.0 : 20.0;
inline constexpr double kRoundRowMs = kFlash ? 4.7 : 1.0;
inline constexpr double kDraftPassMs = kFlash ? 1.9 : 1.0;
// MTP rounds that choose their depth per draft (draft_depth.h) unless told otherwise; false: always the option's depth.
inline constexpr bool kMtpAdaptive = kFlash;

}  // namespace fp4::profile
