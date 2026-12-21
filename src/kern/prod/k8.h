// k8.h - K8, the canonical product of design A1/A6 for int8-row matrices (stage 2): y[n][r] = scale[r] *
// sum_k q[r][k] * bf16(x[n][k]), q in [-127, 127] with one f32 scale per row applied once after the K-plan's sum.
// The sum is K0's (prod.h) on the exactly decoded weights (an int8 is exact in bf16), so a K8 matrix gives the bits
// of the BF16 product of its expanded weights times the row scale, in decode and in prompt chunks alike. README.md.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/kern/prod/prod.h"

#if defined(__CUDACC__)
#define FP4_K8_HD __host__ __device__
#else
#define FP4_K8_HD
#endif

namespace fp4::kern {

// One int8-row matrix resident on the device: M * K code bytes in fragment order (k8_offset), stored excess-128
// (byte = q + 128, so the decode needs no sign handling), then `scale` [M] f32. M % 16 == 0, K % 256 == 0.
// `chains` is its K-plan (A1), fixed per matrix: prod8_chains(M, K). The prompt path runs the BF16 tiles with it.
struct K8Matrix {
    int M = 0, K = 0;
    int chains = 1;
    const uint8_t* w = nullptr;
    const float* scale = nullptr;
};

// Bytes of one K8 matrix: codes, then the row scales (16-byte aligned: M * K is a multiple of 4,096).
FP4_K8_HD inline constexpr size_t k8_bytes(int M, int K) { return static_cast<size_t>(M) * K + 4ull * M; }

// Fragment order (design F1 for 8 bits): tile T (16 rows) x step s (64 values) is 1,024 contiguous bytes; lane
// l = 4 g + t owns bytes 32 l .. 32 l + 31: row 16 T + g, values 64 s + 16 t .. + 15, then row 16 T + g + 8, the same
// values. One warp reads 1 KiB per step; a lane's 32 bytes are what K0's lane holds as bf16 (prod_core.cuh).
FP4_K8_HD inline size_t k8_offset(int r, int c, int K) {
    const int tile = r >> 4, g = r & 7, hi = (r >> 3) & 1;
    const int s = c >> 6, t = (c >> 4) & 3, b = c & 15;
    return ((static_cast<size_t>(tile) * (K >> 6) + s) * 32 + 4 * g + t) * 32 + hi * 16 + b;
}

// The K-plan rule of K8 (sweep of tests/gate k8_tests, README): the fewest chains in {2, 4, 8} that give at least
// 256 warps (tiles * chains), within K / 64 / chains >= 2 steps.
int prod8_chains(int M, int K);

// Launch shape of the 1..32-row product; 0 = default. Speed only, never a bit.
struct Prod8Launch {
    int groups = 0;   // groups of `chains` warps per CTA (chains * groups <= 8)
    int G = 0;        // steps per load: 2, 4 or 8; must divide K / 64 / chains
    int sm = 0;       // CTAs per SM: 1 = one, 2 = as many as registers and threads allow (as ProdLaunch::sm)
};

// 1..32 rows (decode windows): y[i] = W x[i] for i < n, rows x + (row0 + i) * ldx -> y + (row0 + i) * ldy, where
// n = ncap, or clamp(*n_live - row0, 0, ncap) when n_live is given (read on the device after the PDL wait; so a
// graph can cover rows row0 .. row0 + ncap - 1 of a larger live count). x: f32 (rounded to bf16, RN, at the mma
// input) or bf16 rows (XFmt::x16). One kernel, PDL (streams its first weights before the wait), no allocation.
cudaError_t prod8(const K8Matrix& m, XFmt xf, const void* x, int ldx, float* y, int ldy, int ncap, const int* n_live,
                  cudaStream_t stream, bool pdl = true, int row0 = 0, Prod8Launch launch = {});

// Many rows (prompt chunks): every row with the bits of prod8() for that row alone. x16: bf16 rows (ldx % 8 == 0,
// 16-byte aligned; prod_round_rows(WFmt::bf16, ..)). Up to `loop_rows` rows: ceil(ncap / 32) prod8 calls on 32-row
// slices (reads the int8 weights once per slice); above: the int8 tensor-core tiles of tile_core.cuh (kInt8: codes
// decoded to bf16 in shared memory, K0's mma sequence, the row scale in the store), shape `launch.shape`. `w16` is
// not used any more (M9; it was the bf16 expansion scratch) and may be nullptr. ncap >= 1.
struct Prod8RowsLaunch {
    int loop_rows = 64;
    int shape = 0;   // tiles: 0 = prod8_default_shape; 1: 64 x 128, 2: 128 x 64, 3: 128 x 128 (as ProdTileLaunch)
};
int prod8_default_shape(const K8Matrix& m, int ncap);
size_t prod8_rows_scratch(const K8Matrix& m);   // bytes of prod8_expand's output (tests); prod8_rows needs none
// `gate`: behind a row gate (prod.h RowGate; the int8 tiles only: ncap > max(loop_rows, 32), shapes 1 and 3, one CTA
// per tile).
cudaError_t prod8_rows(const K8Matrix& m, const uint16_t* x16, int ldx, float* y, int ldy, int ncap, const int* n_live,
                       cudaStream_t stream, bool pdl, uint16_t* w16, Prod8RowsLaunch launch = {},
                       const RowGate* gate = nullptr);

// The matrix's weights as bf16 [M][K] row-major (exact): w16[r][k] = q[r][k]. PDL: waits before it writes.
cudaError_t prod8_expand(const K8Matrix& m, uint16_t* w16, cudaStream_t stream, bool pdl = true);

// Quantization (load time, design A6): BF16 [M][K] row-major -> codes in fragment order + row scales.
// scale[r] = amax_r / 127 (f32), q = round-to-nearest-even(w / scale[r]) clamped to [-127, 127]; an all-zero row
// gets scale 0. `w8` (M * K bytes) and `scale` must not overlap `bf16`. One CTA per row; stream order, no PDL.
cudaError_t prod8_quantize(const uint16_t* bf16, int M, int K, uint8_t* w8, float* scale, cudaStream_t stream);

// The default launch shape of prod8 (tests, sweeps).
Prod8Launch prod8_default_launch(const K8Matrix& m, int ncap);

// ---- W8A8 (2026-12-09, stage-2 group dense_a8): the same K8 matrices times int8 activation rows.
// y[n][r] = (float(sum_k q[r][k] * a[n][k]) * scale[r]) * xs[n], the sum exact in int32 (|sum| < 2^31 for K <= 65,536),
// so it does not depend on k order, chains or tile shape: every form (tiles, 1..32-row loop) gives the same bits.
// a[n][k] = clamp(rn(bf16(x[n][k]) / xs[n]), -127, 127), xs[n] = amax_k |bf16(x[n][k])| / 127 (f32 division; an
// all-zero row gets xs = 0 and codes 0): prod8a8_quantize, the same for f32 rows (rounded to bf16 first, RN) and
// bf16 rows. Activation rows: `ldq` bytes apart (ldq % 16 == 0, >= K), 16-byte aligned.
cudaError_t prod8a8_quantize(XFmt xf, const void* x, int ldx, int K, int8_t* q, int ldq, float* xs, int ncap,
                             const int* n_live, cudaStream_t stream, bool pdl = true);
// The same quantization of bf16 rows behind a row gate (prod.h RowGate `in`, e.g. the GDN scan), publishing its own
// progress in `out` (out.nwords CTAs, one word each; out.exits is the gated product's), for prod8a8_rows(..., &out)
// behind it: the W8A8 out_proj runs behind the scan as the K8 one does. K = 2,048 or 4,096. Same codes and scales.
cudaError_t prod8a8_quantize_gated(const uint16_t* x16, int ldx, int K, int8_t* q, int ldq, float* xs, int ncap,
                                   const int* n_live, const RowGate& in, const RowGate& out, cudaStream_t stream,
                                   bool pdl = true);
// 1..32 rows (decode windows), as prod8: rows q + (row0 + i) ldq, xs[row0 + i] -> y + (row0 + i) ldy. The int8
// mma loop of k8_core.cuh (XT = int8_t); the int32 sums equal the tiles' exactly.
cudaError_t prod8a8(const K8Matrix& m, const int8_t* q, int ldq, const float* xs, float* y, int ldy, int ncap,
                    const int* n_live, cudaStream_t stream, bool pdl = true, int row0 = 0, Prod8Launch launch = {});
// Many rows (ncap >= 1), as prod8_rows: up to 32 prod8a8, up to loop_rows 32-row slices, above the int8 tensor-core
// tiles (mma m16n8k32 s8, int32 sums; shape 0 = prod8a8_default_shape, 1-7 see k8.cu). `gate` as prod8_rows.
int prod8a8_default_shape(const K8Matrix& m, int ncap);
cudaError_t prod8a8_rows(const K8Matrix& m, const int8_t* q, int ldq, const float* xs, float* y, int ldy, int ncap,
                         const int* n_live, cudaStream_t stream, bool pdl = true, Prod8RowsLaunch launch = {},
                         const RowGate* gate = nullptr);

// ---- W8A8 groups (2026-12-09, dense_a8's default arithmetic; NIBBLER_A8_GROUP=row selects the row form above): a
// power-of-two scale per 32 activation values. Group G = values 32 G .. 32 G + 31 of a row: p = the smallest 2^e >=
// amax_G / 127 (f32 division; 0 for an all-zero group), a[k] = clamp(rn(bf16(x[k]) / p), -127, 127) (exact division).
// y[n][r] = scale[r] * acc, acc = the K-plan's pairwise tree (k8.h chains, as K8) of the chain sums, a chain's sum
// starting at 0 and adding float(s_G) p_G for its groups in ascending order (one fma: s_G = sum_k q[r][k] a[k] over
// the group, exact in int32 and in f32 since |s_G| < 2^19, times 2^e exact). Every form (tiles, 1..32-row loop) does
// these operations in this order: the same bits (A1).
// Rows: codes `ldq` bytes apart (ldq % 16 == 0, >= K, 16-byte aligned) in group order: within each 64-value step,
// byte 16 t + 8 i + b holds value 32 i + 8 t + b (t 0..3, i 0..1, b 0..7: an mma lane's 16 bytes are its 8 values
// of both groups). Scales: xs[n * K / 32 + G] (f32).
cudaError_t prod8g_quantize(XFmt xf, const void* x, int ldx, int K, int8_t* q, int ldq, float* xs, int ncap,
                            const int* n_live, cudaStream_t stream, bool pdl = true);
cudaError_t prod8g_quantize_gated(const uint16_t* x16, int ldx, int K, int8_t* q, int ldq, float* xs, int ncap,
                                  const int* n_live, const RowGate& in, const RowGate& out, cudaStream_t stream,
                                  bool pdl = true);
cudaError_t prod8g(const K8Matrix& m, const int8_t* q, int ldq, const float* xs, float* y, int ldy, int ncap,
                   const int* n_live, cudaStream_t stream, bool pdl = true, int row0 = 0, Prod8Launch launch = {});
// Tiles: shape 0 = prod8g_default_shape, 1-5 as prod8a8_rows (128-row shapes 3-5 only for K-plans of <= 4 chains,
// else shape 1), 6 = the TMA tiles below (matrices of 2 chains; others take the default).
int prod8g_default_shape(const K8Matrix& m, int ncap);
cudaError_t prod8g_rows(const K8Matrix& m, const int8_t* q, int ldq, const float* xs, float* y, int ldy, int ncap,
                        const int* n_live, cudaStream_t stream, bool pdl = true, Prod8RowsLaunch launch = {},
                        const RowGate* gate = nullptr);
// The same product for matrices of 2 chains on TMA-fed tiles (k8tma.cu, lever 23: one thread feeds the stages by
// TMA, ldmatrix weight fragments, 64 x 64 warp tiles, the two chains on two warp groups): the bits of the tiles
// above. prod8g_rows takes it by default from 1,024 rows without a gate (prod8g_default_shape -> 6) unless
// NIBBLER_K8_TMA=0. Needs q, xs and the codes 16-byte aligned (prod8g_tma_ok); y rows col < n are written.
bool prod8g_tma_enabled();
// Tests and lab: 1 / 0 force the TMA tiles on / off for calls made or captured after it, -1 the environment again.
void prod8g_tma_select(int on);
bool prod8g_tma_ok(const K8Matrix& m, int ncap, const int8_t* q, int ldq, const float* xs);
cudaError_t prod8g_tma_rows(const K8Matrix& m, const int8_t* q, int ldq, const float* xs, float* y, int ldy, int ncap,
                            const int* n_live, cudaStream_t stream, bool pdl = true);

}  // namespace fp4::kern
