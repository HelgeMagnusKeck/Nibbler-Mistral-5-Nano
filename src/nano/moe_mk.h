// moe_mk.h - the MoE FFN block of a decode step (1..8 rows) as one persistent kernel (lever 7, stage A): router,
// route, grouping, latent down, the routed experts' w1 and w2 (sparse or grouped dense), the w2 parts' tree with the
// combine, latent up, the shared expert and the stream write with the next block's reads, in phases that other CTAs
// of the same launch wait for through counters instead of kernel boundaries. Every phase runs the arithmetic of the
// kernel it replaces in the same order, so the values have the graph path's bits. Plain types: host C++ and CUDA.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "src/kern/prod/k8.h"
#include "src/kern/prod/prod.h"
#include "src/nano/kernels.h"
#include "src/nano/moe_decode.h"
#include "src/nano/moe_prompt.h"

namespace fp4::nano::k {

inline constexpr int kMkRows = 8;        // rows of a decode step the kernel takes (NT = 1)
inline constexpr int kMkCounters = 16;   // unsigned words of the counter block (zero before the first launch)

struct MkArgs {
    int n = 0;                       // rows, 1 .. kMkRows
    const uint16_t* xs = nullptr;    // the shortcut read (router, latent down): bf16 [n][3072]
    const uint16_t* xf = nullptr;    // the FFN read (shared expert): bf16 [n][3072]
    kern::ProdMatrix gate{};         // router, BF16
    const float* bias = nullptr;
    float* fz = nullptr;             // router output f32 [n][512]
    int32_t* ids = nullptr;          // [n][10]
    float* wts = nullptr;            // [n][10]
    kern::K8Matrix down{}, up{};
    uint16_t* lat16 = nullptr;       // f16 latent rows [n][768]
    float* xc = nullptr;             // the combine's rounded sums f32 [n][768]
    uint16_t* rn = nullptr;          // the combine's output bf16 [n][768]
    float* froute = nullptr;         // routed branch f32 [n][3072]
    bool sh4 = false;                // shared expert NVFP4 (true) or K8
    kern::ProdMatrix sh1_4{}, sh2_4{};
    kern::K8Matrix sh1_8{}, sh2_8{};
    uint16_t* sm16 = nullptr;        // shared activation rows [n][4096] (f16 for NVFP4 w2, else bf16)
    float* fsh = nullptr;            // shared expert f32 [n][3072]
    ExpertSet set{};
    MoeGroup grp{};
    uint16_t* a16 = nullptr;         // experts' h f16 [slots][4096]
    bool sparse = false;             // moe_sparse: w2 over the units in use (parts), else grouped dense w2 into fy
    float* parts = nullptr;          // [pairs][8][768]
    float* fy = nullptr;             // [pairs][768]
    const uint16_t* lnorm = nullptr;
    uint16_t* R = nullptr;           // streams [n][3][3072]
    Write3 w{};
    ReadTo q0{}, q1{};
    int nq = 0;                      // reads after the write (0..2)
    unsigned* sync = nullptr;        // kMkCounters words, zero; the kernel leaves them zero
    // CTA ranges of the first phase (host-chosen by bytes): router [0, gr), latent down [gr, gr + gd), shared w1 rest
    int gr = 0, gd = 0;
};

// CTAs of one launch (48 SMs x the CTAs resident per SM); 0 if the kernel cannot run.
int moe_mk_grid();
// One launch on s: cooperative (all CTAs resident, so the waits cannot deadlock), PDL when pdl (its first weights
// stream while the kernel before ends).
cudaError_t moe_mk(MkArgs a, cudaStream_t s, bool pdl);   // pdl: also needs NIBBLER_NANO_PDL, NIBBLER_NANO_MK_PDL not 0

}  // namespace fp4::nano::k
