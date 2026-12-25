// head_screen.h - option head_screen (README "Head screen"): decode rows score every id with a 4-bit screen of the
// K8 head (int4 levels since lever 92, NVFP4 before), prove with a per-id bound which ids can still matter, and rescore exactly those from the K8 head, which lives
// in pinned mapped host memory (one copy on the GPU: the screen). The rescored values are the K8 product's own bits
// (gathered rows, the head's K-plan), every other id provably lies below the row's threshold, so argmax and the
// sampler's candidates are those of the full head; a row whose survivors exceed the cap reads the full head instead.
//
// The bound. z_v = the K8 product (s_v sum_j q_vj x_j), y_v = the screen's product (scale2 sum_j c_vj x_j), x the row
// (bf16 values; the screen reads them as f16, exact in f16's range, checked). In exact arithmetic
// z*_v - y*_v = r_v . x with r_v = s_v q_v - w4_v, so |z*_v - y*_v| <= ||r_v|| ||x|| (Cauchy-Schwarz); each product's
// f32 sums differ from the exact ones by at most c sum_j |a_j| <= c ||w|| ||x||, c = kSumErr of head_screen.cu (1e-3
// for Nano: 3,072 additions at <= 2 ulp each would be 7.3e-4; 2e-3 for Flash's 5,632: 1.34e-3). So |z_v - y_v| <= E_v X
// with E_v = ||r_v|| + c (||w8_v|| + ||w4_v||) (rounded up, per id,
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
#include <vector>

#include "src/kern/prod/k8.h"
#include "src/kern/prod/prod.h"

namespace fp4::nano {

// The screen: [262144][3072] 4-bit codes and E4M3 scales in kern/prod's fragment order (kern::prod reads it), quantized
// at load from the K8 head's values, and the bound E_v per id. int4 (kern/prod WFmt::int4, lever 92, README "Int4 head
// screen"): per 16 values the scale of least squared error among e4m3(f amax / 7.5 / scale2), f = 0.7 .. 1, the codes
// the nearest mid-rise levels; NVFP4 (NIBBLER_NANO_SCREEN_I4=0): convert.h nvfp4_block, searched scales. The proof
// below holds for either: E_v is computed from the screen's own values.
struct HeadScreen {
    kern::ProdMatrix m{};
    const float* bound = nullptr;   // [262144]
    kern::ProdMatrix bx{};          // Reduced: x' = bx x (bf16 [d + kReducedPad][K]), m then [262144][d] and no bound
    bool reduced() const { return bx.w != nullptr; }
};

// ---- Reduced (option head_basis, README "Reduced head screen"): the screen in d < K dimensions. A basis file holds the
// head's mean row w0 and two matrices Bw, Bx ([d][K], Bw^T Bx a projection close to the identity on the model's hidden
// rows): y_v = (Bw (w_v - w0)) . (Bx x) in NVFP4, z_v = y_v + w0 . x + an error with no useful bound (Cauchy-Schwarz lets
// every id through). So the ids to rescore are chosen by rank: the best kReducedGreedy (margin 0), kReducedSampled / 2
// (margin up to kReducedNear) or kReducedSampled screened ids of a row, whole bins of 1/16 below its best. A row whose left-out ids reach within kReducedSlack of its
// threshold L - margin reads the full head. NOT exact: an id that matters can be missed when its screened rank is
// worse; how often is measured, not proved. The choice depends on the row alone.
inline constexpr int kReducedGreedy = 512, kReducedSampled = 2048;
inline constexpr int kReducedBins = 1024;     // of 1/16
inline constexpr int kReducedPad = 16;        // rows of bx behind the basis: w0, then zeros
inline constexpr float kReducedSlack = 2.f;
inline constexpr float kReducedNear = 3.01f;   // min-p 0.05 at temperature 1
struct HeadBasis {
    int d = 0;
    std::vector<float> mean;           // [K]
    std::vector<uint16_t> bw, bx;      // bf16 [d][K]
};
size_t head_reduced_bytes(int d);
// The screen's rows of the H given ids (device; H % 16 == 0) as a matrix of their own in dst (H d 9 / 16 bytes): the
// drafts' hot head. In stream order.
cudaError_t head_reduced_rows(const HeadScreen& h, const int32_t* ids, int H, uint8_t* dst, kern::ProdMatrix& out, cudaStream_t s);
// The screen of the K8 head in the basis, into region (256-byte aligned, head_reduced_bytes(d)); synchronises.
cudaError_t head_reduced_build(const kern::K8Matrix& head, const HeadBasis& b, void* region, HeadScreen& out, cudaStream_t s);

// Device bytes of the screen region (codes, scales, bounds, two words), the same for both forms.
size_t head_screen_bytes();
// The engine's form: int4 unless NIBBLER_NANO_SCREEN_I4=0.
bool head_screen_int4();
// Builds the screen from the K8 head (`head` may live in mapped host memory) into `region` (256-byte aligned,
// head_screen_bytes()); synchronises the stream.
cudaError_t head_screen_build(const kern::K8Matrix& head, void* region, HeadScreen& out, cudaStream_t s,
                              bool int4 = head_screen_int4());

inline constexpr int kScreenSeeds = 4;   // best screened ids per row rescored first (their best exact value is L)
inline constexpr int kScreenSeedRows = 16;   // seed rows per logits row in the gathered matrix (K8 tiles of 16)

namespace k {

// The screen's product y[r] = scale2 sum_j c_vj x16[r][j] for rows r < n (y row stride ldy), PDL-ready. Its launch form
// depends on n (lever 93, README "Head screen above 32 rows"); every form has prod()'s bits for each row alone (one
// K-chain, the same mma sequence: kern/prod design A1), so y, the survivors and the logits are those of
// kern::prod_rows at every n. NIBBLER_NANO_SCREEN_ROWS=0: prod_rows' own forms, as before.
cudaError_t screen_product(const HeadScreen& hs, const uint16_t* x16, int n, float* y, int ldy, cudaStream_t s);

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
// Reduced: zeroes hist [n][kReducedBins] and count [n]; then, after the seeds' exact values, the row's ids by rank into
// list / count (as screen_collect; count over any cap: the full head), every other y plus the row's shift xr[r][d].
cudaError_t reduced_seed_prep(int n, int32_t* hist, int32_t* count, cudaStream_t s);
cudaError_t reduced_pick(float* y, int ldy, int n, const int32_t* seeds, const float* seedz, int ldz, const float* margin, const float* xr, int ldr,
                         int32_t* hist, float* best, int32_t* cut, int32_t* list, int cap, int32_t* count, cudaStream_t s);
// A draft's choice: per row the C best of its V screened values into list [n][C] (filled up with the best), the row's
// shift added to all of them; the caller rescores the C and takes the argmax. A draft only changes the speed.
inline constexpr int kReducedDraft = 128;
cudaError_t reduced_draft_pick(float* y, int ldy, int V, int n, const float* xr, int ldr, int C, int32_t* list, cudaStream_t s);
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
// The rescoring of rows r < n, count[r] ids each (host values, 1 .. cap; list[r] padded by screen_finish): the lists
// cut into batches of at most C gathered rows (C a multiple of 16; a row split over batches as needed), each batch
// screen_gather into dst_w / dst_scale (C rows), the K8 product of each segment's rows with its row of x (bf16, ldx
// apart; the head's K-plan) into z (C values), screen_scatter into the logits rows. Stream order, no sync.
// The products run without PDL: a K8 product streams its first weights before its PDL wait (kStaticWeights), and here
// its weights are the rows the gather before it is still writing, so with PDL it could read an earlier batch's rows
// and give a survivor another id's value (wrong tokens on a DGX Spark, 0.4.11-0.4.13). pdl_products: with PDL as
// before the fix (nano_screen_test, to show the race where the GPU runs it).
cudaError_t screen_rescore(const kern::K8Matrix& head, const int32_t* list, int cap, const int32_t* count, int n, int C,
                           const uint16_t* x, int ldx, uint8_t* dst_w, float* dst_scale, float* z, float* logits, int ld,
                           cudaStream_t s, bool pdl_products = false);

}  // namespace k

}  // namespace fp4::nano
