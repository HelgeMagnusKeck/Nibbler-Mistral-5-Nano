// head2.h - the stage-2 output head (design A15, spec 07 7.2): lm_head as int16 fixed point in two byte planes (high,
// low) in place of the BF16 head, 2 bytes per weight, one copy. Pass 1 reads only the high plane (508.6 MB) and
// bounds every id; pass 2 rescores with both planes every id whose upper bound reaches the K-th best lower bound,
// so the top-K (value desc, id asc) equals the top-K of a full two-plane pass exactly. Rows that need the whole
// distribution (log-probabilities over the vocabulary) or whose candidate set overflows run the full two-plane
// pass. PDL kernels, graph-capturable, no allocation; a row's bits never depend on the other rows. See README.md.
#pragma once

#include "src/kern/head/head.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace fp4::kern {

// Layout of the converted head in the 1,017,118,720 bytes of the BF16 lm_head: 15,520 tiles of 16 vocab rows, tile T
// at T * 65,536: the high plane [16][2048] (32 KB) then the low plane [16][2048] (32 KB). Weight (v, i) is
// s_v * (256 h + l) with h = hi - 128 in [-127, 127] and l = lo - 128 in [-128, 127] (bytes in offset binary).
inline constexpr int kHead2Tiles = kHeadVocab / 16;
inline constexpr size_t kHead2TileBytes = 65536;
inline constexpr int kHead2MaxCand = 2048;   // rescored ids per row; a larger candidate set runs the full pass
inline constexpr int kHead2CodeMax = 32639;  // |256 h + l| <= this, so h fits [-127, 127]

// The converted head: planes (the former BF16 buffer) and the per-id table {s_v, e2_v} (f32 pairs): s_v the row
// scale (amax / 32639), e2_v = sqrt(sum_i l_i^2) rounded up (the Cauchy-Schwarz bound of the low plane).
// Approximate head (README "Approximate head", engine NIBBLER_HEAD_APPROX=C): with approx = C > 0 and `screen` an NVFP4
// copy of the whole BF16 head (draft_screen_build with hot = 0: 248,320 x 2048), head2 and head2_full score every id
// with the screen (y_v, prod on the f16 rows), keep per row the ids with y_v >= the C-th largest y_v (C ids, more on a
// tie) and take every result from their exact two-plane values: screened rows rescore them (no interval, no bound),
// full rows run the full pass and set every other logit to -inf, so argmax, top-k, lse and log-probabilities are those
// of the distribution renormalised over the candidates. Lossy only when an exact top-k id is not among them. The
// candidate set is a function of the row alone (prod is row-independent), so A1 holds as before. 1 <= C <= 480.
struct Head2 {
    const void* planes = nullptr;
    const float2* table = nullptr;
    ProdMatrix screen{};
    int approx = 0;
    // exact_full: rows flagged in full_rows (head2; head2_full's optional full_rows) keep the exact head, every logit
    // exact (no screen, no -inf): requests that want logprobs see the full vocabulary. The engine sets it.
    bool exact_full = false;
};
inline constexpr int kHead2ApproxMax = 480;

// Device bytes of the table: kHeadVocab * 8 = 1,986,560 (a separate allocation, 256-byte aligned).
size_t head2_table_bytes();

// Converts the BF16 lm_head IN PLACE into the two planes and fills `table`. Enqueued on `stream` (no sync, no PDL);
// one CTA per tile reads its 64 KB before it writes them, so no other memory is needed. Call once at load, after
// everything that reads the BF16 head (draft_screen_build), before any capture. Deterministic: the bytes are a
// function of the BF16 values only (host reference: head2_convert_host).
cudaError_t head2_convert(void* lm_head, float2* table, cudaStream_t stream);

// Host reference of the conversion of one row (2048 BF16 values): hi, lo bytes and {s, e2}. Same bits as the GPU.
void head2_convert_row_host(const uint16_t* w, uint8_t* hi, uint8_t* lo, float2* sv);

// Scratch of head2(), head2_scores() and head2_rescore_ids() (256-byte aligned base); overwritten by every call.
size_t head2_scratch_bytes();

// The stage-2 head for 1..32 rows. h rows: f32 or bf16 (xf = x16, as the stage-1 head), rounded once to f16 for all
// products. n = ncap, or min(ncap, *n_live) read on the device. 1 <= k <= kHeadMaxK.
// k_row: optional device int[ncap], the row's own top-k (greedy rows 1, sampling rows their top-k): the screen of row
// j keeps K_j = min(k, max(1, k_row[j])) (fewer rescored ids); top_id/top_logit ranks K_j..k-1 of a screened row are
// -1 / -inf (a full row fills all k). nullptr: K_j = k.
// full_rows: optional device int[ncap]; a row with full_rows[j] != 0 runs the full two-plane pass (exact logits for
// every id, exact lse). Results per row j < n, the stage-1 HeadOut:
//   argmax, max_logit, top_id[k], top_logit[k]: exact two-plane values, (value desc, id asc), every row.
//   lse, top_logprob: exact for full rows; NaN for screened rows (their denominator is not computed).
//   logits[j]: full rows: the two-plane logits; screened rows: the pass-1 scores a_v = s_v 256 (h . x).
// full_out: optional device int[ncap]: 1 if row j ran the full pass (asked for, or more than kHead2MaxCand
// candidates), else 0. Kernels: 9 PDL launches (prep, pass 1 with the chunk maxima, tau, collect, rescore, rank, full
// pass, 2 of head_select_rows); the full pass and its selection exit at once when no row needs them.
// screened (approximate head only, m.approx > 0): out.logits already holds the screen's y of these rows, written by
// head2_screen_rows; the screen product is skipped, every result has the same bits.
cudaError_t head2(const Head2& m, XFmt xf, const void* h, int ldh, int ncap, const int* n_live, int k,
                  const int* k_row, const int* full_rows, const HeadOut& out, int* full_out, void* scratch, cudaStream_t stream,
                  bool pdl = true, bool screened = false);

// The approximate head's screen for any number of rows (wide copy rounds, src/engine README): y[j][v] for j < n (n as
// in prod_rows), the bits head2's own screen product gives row j (f16 rows rounded as head2's prep does, then
// prod_rows, which equals prod per row, A1). One read of the 286 MB screen for all rows, where head2 in 32-row slices
// reads it once per slice; then head2(..., screened = true) per slice. f32 rows only; x16: scratch of ncap x 2048
// uint16_t (16-byte aligned). Needs m.approx > 0.
cudaError_t head2_screen_rows(const Head2& m, const float* h, int ldh, int ncap, const int* n_live, float* y, int ldy,
                              uint16_t* x16, cudaStream_t stream, bool pdl = true);

// Pass 1 only: scores[j][v] = a_v (stride lds >= kHeadVocab, % 4 == 0) for j < n. With head_select(..., k = 16, ...)
// on these scores: the drafter's candidates from the high plane (top-k by a_v; approximate values).
cudaError_t head2_scores(const Head2& m, XFmt xf, const void* h, int ldh, int ncap, const int* n_live, float* scores,
                         int lds, void* scratch, cudaStream_t stream, bool pdl = true);

// Exact two-plane logits of given ids: z[j][i] for ids[j * n_ids + i], i < n_ids (n_ids <= kHead2MaxCand), j < n.
// The same bits as the full pass and as head2's rescoring. row_n: optional device int[ncap], row j scores only its
// first row_n[j] <= n_ids ids (the rest of z[j] is left as it is).
cudaError_t head2_rescore_ids(const Head2& m, XFmt xf, const void* h, int ldh, int ncap, const int* n_live,
                              const int* ids, int n_ids, float* z, void* scratch, cudaStream_t stream, bool pdl = true,
                              const int* row_n = nullptr);

// Full two-plane logits for every row (tests, debug forward): logits[j][v] for all v, then head_select's argmax, lse
// and top-k. Same as head2 with every row flagged full.
cudaError_t head2_full(const Head2& m, XFmt xf, const void* h, int ldh, int ncap, const int* n_live, int k,
                       const HeadOut& out, void* scratch, cudaStream_t stream, bool pdl = true, const int* full_rows = nullptr);

// Counters of the last head2() call, for tests and logs (device, inside the scratch): per row the number of
// rescored candidates (> kHead2MaxCand: overflowed) and the threshold tau. Pointers into `scratch`.
const int* head2_debug_counts(const void* scratch);
const float* head2_debug_tau(const void* scratch);

// Launch shape of pass 1 (tests and sweeps; changes speed only, never a bit): CTAs per SM of the persistent kernel
// (<= 0: default by n), warps per CTA (1..8), chunks of 64 values per load unit (8 or 16).
extern int g_head2_p1_ctas, g_head2_p1_warps, g_head2_p1_g;

}  // namespace fp4::kern
