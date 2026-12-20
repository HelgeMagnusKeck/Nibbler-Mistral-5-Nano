// head_screen.h - option head_screen (README "Head screen"): decode rows score every id with an NVFP4 screen of the
// K8 head, prove with a per-id bound which ids can still matter, and rescore exactly those from the K8 head, which lives
// in pinned mapped host memory (one copy on the GPU: the screen). The rescored values are the K8 product's own bits
// (gathered rows, the head's K-plan), every other id provably lies below the row's threshold, so argmax and the
// sampler's candidates are those of the full head; a row whose survivors exceed the cap reads the full head instead.
//
// The bound. z_v = the K8 product (s_v sum_j q_vj x_j), y_v = the screen's product (scale2 sum_j c_vj x_j), x the row
// (bf16 values; the screen reads them as f16, exact in f16's range, checked). In exact arithmetic
// z*_v - y*_v = r_v . x with r_v = s_v q_v - w4_v, so |z*_v - y*_v| <= ||r_v|| ||x|| (Cauchy-Schwarz); each product's
// f32 sums differ from the exact ones by at most 1e-3 sum_j |a_j| <= 1e-3 ||w|| ||x|| (3,072 additions at <= 2 ulp
// each would be 7.3e-4). So |z_v - y_v| <= E_v X with E_v = ||r_v|| + 1e-3 (||w8_v|| + ||w4_v||) (rounded up, per id,
// built at load) and X = max(1, ||x||) (rounded up, per row). A row's threshold is t = L - margin, L the largest exact
// value of its 4 best screened ids (a lower bound of the row's maximum M); every id with y_v + E_v X >= t is rescored.
// An id left out has z_v <= y_v + E_v X < t <= M - margin, so it is neither the argmax (margin 0) nor a candidate of
// the min-p sampler (margin T (ln(1/min_p) + 2e-3) + 1e-4: the GPU's f32 floor max + T (ln(min_p) - 1e-3) and the host's
// float min-p test, with room for their rounding while |M| < 1536). Its logit stays the screen's y_v < t (not exact).
// A row with |L| >= 1024 or an upper bound >= 1536 (also a non-finite x or seed) reads the full head.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/kern/prod/k8.h"
#include "src/kern/prod/prod.h"

namespace fp4::nano {

// The screen: NVFP4 [262144][3072] in kern/prod's fragment order (prod_rows reads it), quantized at load from the K8
// head's values (convert.h nvfp4_block, searched scales, scale2 from their amax), and the bound E_v per id.
struct HeadScreen {
    kern::ProdMatrix m{};
    const float* bound = nullptr;   // [262144]
};

// Device bytes of the screen region (codes, scales, bounds, two words).
size_t head_screen_bytes();
// Builds the screen from the K8 head (`head` may live in mapped host memory) into `region` (256-byte aligned,
// head_screen_bytes()); synchronises the stream.
cudaError_t head_screen_build(const kern::K8Matrix& head, void* region, HeadScreen& out, cudaStream_t s);

inline constexpr int kScreenSeeds = 4;   // best screened ids per row rescored first (their best exact value is L)
inline constexpr int kScreenSeedRows = 16;   // seed rows per logits row in the gathered matrix (K8 tiles of 16)

namespace k {

// Per row r < n of x (bf16 [n][3072]): x16 = f16 of the values, xn[r] = X = max(1, ||x||) rounded up (+inf when a
// value lies above f16's range or is not finite: every id then survives and the row reads the full head); count[r] = 0.
cudaError_t screen_prep(const uint16_t* x, int n, uint16_t* x16, float* xn, int32_t* count, cudaStream_t s);
// The 4 largest y of each row (ties: the lower id), ids [n][16] (the 4, then the first repeated). Two passes: the 4
// best of each 4,096 ids into scratch (screen_seed_scratch(n) bytes), then the 4 best of those.
size_t screen_seed_scratch(int n);
cudaError_t screen_seeds(const float* y, int ldy, int n, void* scratch, int32_t* seeds, cudaStream_t s);
// Every id v with y_v + E_v X_r >= L_r - margin[r] (L_r = max of seedz[r][16 r .. 16 r + 15]) into list[r] (unsorted,
// at most cap; count[r] counts them all). count must be zero before (screen_prep zeroes it).
cudaError_t screen_collect(const float* y, int ldy, int n, const float* bound, const float* xn, const float* seedz, int ldz,
                           const float* margin, int32_t* list, int cap, int32_t* count, cudaStream_t s);
// Rows r < n with count[r] <= cap: list[r] padded to a multiple of 16 with its first id; counts copied to out (mapped).
cudaError_t screen_finish(int n, int32_t* list, int cap, const int32_t* count, int32_t* out, cudaStream_t s);

// Rescoring in batches: segment i is cnt[i] ids of row row[i] from its list entry lo[i] on (list + row[i] cap + lo[i];
// lo a multiple of 16), gathered as K8 rows at dst rows off[i] .. off[i] + round16(cnt[i]).
struct ScreenSegs {
    int n = 0;
    int row[128], cnt[128], off[128], lo[128];
};
cudaError_t screen_gather(const kern::K8Matrix& head, const int32_t* list, int cap, const ScreenSegs& g, uint8_t* dst_w,
                          float* dst_scale, cudaStream_t s);
// logits[row[i]][id] = z[off[i] + j] for the j-th id of segment i.
cudaError_t screen_scatter(const float* z, const int32_t* list, int cap, const ScreenSegs& g, float* logits, int ld,
                           cudaStream_t s);

}  // namespace k

}  // namespace fp4::nano
