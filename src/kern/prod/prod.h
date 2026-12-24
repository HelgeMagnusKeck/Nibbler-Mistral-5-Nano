// prod.h - the canonical matrix product of design A1 for 1..32 activation rows: y[n][M] = x[n][K] W^T with W in
// BF16 as shipped (K0) or NVFP4 in fragment order (K3). One kernel launch, PDL-ready, graph-capturable, allocates
// nothing. Row r of the result has the same bits whatever n and whatever the other rows are. See README.md.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace fp4::kern {

// int4 (src/nano's head screen, lever 92): NVFP4's layout and scales (E4M3 per 16 values, at most 125 here; scale2),
// each code u the mid-rise level (u - 7.5) s, a 32-bit code word's values 2p, 2p + 1 at its nibbles p, 4 + p. Read by
// prod() from f16 rows (the loop, not the staged kernel) and by prod_rows / prod_rows_tiles for one-chain matrices;
// not gated, no A4.
enum class WFmt : uint8_t { bf16 = 0, nvfp4 = 1, int4 = 2 };
// Activation rows: f32 (rounded to bf16 / f16 inside the kernel, RN) or already rounded 16-bit values (bf16 for
// a BF16 matrix, f16 for an NVFP4 matrix). Both give the same bits for the same f32 values.
enum class XFmt : uint8_t { f32 = 0, x16 = 1 };

// One weight matrix resident on the device. `chains` is its K-plan (A1): K is cut into `chains` equal runs of
// 64-value steps whose sums meet in a fixed pairwise tree. It is a property of the matrix, chosen once at load
// (prod_chains), and must never change with n: it is the only thing besides the weights that decides the bits.
struct ProdMatrix {
    WFmt fmt = WFmt::bf16;
    int M = 0, K = 0;          // rows (outputs), columns (inputs). K % 64 == 0 (BF16), K % 256 == 0 (NVFP4)
    int chains = 1;            // 1, 2, 4 or 8; BF16: K / 64 / chains >= 1, NVFP4: K / 64 / chains % 4 == 0
    const void* w = nullptr;   // BF16: [M][K] row-major, 16-byte aligned. NVFP4: codes in fragment order
    const void* s = nullptr;   // NVFP4: block scales in fragment order (prod_nvfp4_layout)
    float scale2 = 1.f;        // NVFP4: weight_scale_2, multiplies the finished f32 sum once; BF16: unused
};

// Launch shape; 0 = the built-in default for the matrix and n. Changes speed only, never a bit of the result.
struct ProdLaunch {
    int groups = 0;   // groups of `chains` warps per CTA (chains * groups <= 8)
    int ctas = 0;     // grid size cap (the grid is at most one tile per group)
    int G = 0;        // steps per load: 1 or 2 (BF16), 4 or 8 (NVFP4); must divide K / 64 / chains
    int sm = 0;       // CTAs per SM: 1 = one (the kernel reserves all 16 named barriers), 2 = as many as registers and
                      // threads allow (constant barrier ids, README "Barriers")
    int staged = 0;   // NVFP4 with 16-bit rows: -1 = the per-tile loop (prod_core.cuh run), 1 = the activations staged
                      // once per CTA, the chains of a tile in a cluster (prod.cu stg; with staged, `ctas` caps the
                      // clusters). Default: staged from 16 rows for M >= 2048 (README "W4 decode at 17-32 rows")
};

// The K-plan rule used for every matrix of the engine (README "K-plan"): enough chains that the matrix alone keeps
// about 2,048 warps busy, within the format's limits. per_call = matrices of this shape read by one launch (8 for
// the routed experts of a decode row).
int prod_chains(WFmt fmt, int M, int K, int per_call = 1);

// y[i][0..M-1] (row stride ldy floats) = W x[i] for i < n, where x[i] starts at x + i * ldx elements (float or
// uint16_t per xf; ldx % 8 == 0, 16-byte aligned). n = ncap, or min(ncap, *n_live) when n_live is given: it is
// read on the device after the previous kernel finished (row tables in device or mapped memory, design F3).
// Rows n..ncap-1 of y are not written. 1 <= ncap <= 32. With pdl the kernel may start while the previous kernel
// runs: it streams its first weights, then waits for it before reading x, n_live or writing y.
cudaError_t prod(const ProdMatrix& m, XFmt xf, const void* x, int ldx, float* y, int ldy, int ncap,
                 const int* n_live, cudaStream_t stream, bool pdl = true, ProdLaunch launch = {});

// Many rows (prompt chunks, design A16): the same product for any number of rows, row i with exactly the bits of
// prod() for that row alone (A1). ncap >= 1 (no upper limit); n = ncap or min(ncap, *n_live) read on the device.
// Up to 32 rows it is prod(); above, tensor-core tiles (tile_core.cuh). The tile path reads 16-bit activation rows
// best (XFmt::x16: bf16 for a BF16 matrix, f16 for NVFP4; ldx % 8 == 0, 16-byte aligned rows); XFmt::f32 rows are
// first rounded into `x16_scratch` (ncap x K uint16_t, may be null for x16) by prod_round_rows. Rows n..ncap-1 of
// y are not written. PDL-ready (the tile kernels wait before they read anything), graph-capturable, no allocation.
cudaError_t prod_rows(const ProdMatrix& m, XFmt xf, const void* x, int ldx, float* y, int ldy, int ncap,
                      const int* n_live, cudaStream_t stream, bool pdl = true, uint16_t* x16_scratch = nullptr);

// Rounds f32 activation rows once, RN, to the 16-bit form the product of a `fmt` matrix reads: bf16 (WFmt::bf16)
// or f16 (WFmt::nvfp4). x16[i][0..cols-1] for i < n (n as in prod_rows). cols % 8 == 0, ldx % 4 == 0,
// ldx16 % 8 == 0. The same values as the rounding inside prod(), so either form gives the same bits.
cudaError_t prod_round_rows(WFmt fmt, const float* x, int ldx, uint16_t* x16, int ldx16, int cols, int ncap,
                            const int* n_live, cudaStream_t stream, bool pdl = true);

// f16 rows of bf16-rounded values for an NVFP4 product (stage-2 modifier dense_w4, README "W4"): x16[i][c] =
// f16(bf16(x[i][c])), f32 rows (xf = f32: rounded to bf16 first, RN) or bf16 rows (xf = x16; in place allowed: x16 ==
// x with ldx16 == ldx). So a product whose prompt-chunk input exists only as bf16 rows (gdn::chunk / qsa::prompt
// out16) and whose decode input is f32 gets the same f16 rows in both paths (A1). cols % 8 == 0, ldx % 8 == 0,
// ldx16 % 8 == 0, 16-byte aligned rows; n as in prod_rows.
cudaError_t prod_round_rows_bh(XFmt xf, const void* x, int ldx, uint16_t* x16, int ldx16, int cols, int ncap,
                               const int* n_live, cudaStream_t stream, bool pdl = true);

// Tile shape of the many-row path (tests and sweeps): 0 = default.
struct ProdTileLaunch {
    int shape = 0;   // 1: 64 x 128 (2 x 4 warps), 2: 128 x 64 (4 x 2 warps), 3: 128 x 128 (2 x 4 warps of 64 x 32);
                     // one-chain NVFP4 / int4 only: 4: 256 x 96 (4 x 2 warps of 64 x 48), 5: 256 x 128 (4 x 2
                     // warps of 64 x 64, 3 stages) (src/nano head screen, lab/screenrows). Every shape: the same bits.
};
cudaError_t prod_rows_tiles(const ProdMatrix& m, const uint16_t* x16, int ldx, float* y, int ldy, int ncap,
                            const int* n_live, cudaStream_t stream, bool pdl, ProdTileLaunch launch);

// Row gate (README "Row gate"): the many-row product runs behind the kernel before it, which publishes its finished
// activation rows. done[0..nwords) are that kernel's progress words (gdn::Layer::done): each the absolute end of
// the rows its writer has finished (monotone within a launch, kRowsDone at its end), stored with release; `exits`
// is one more word. The product launches one CTA per tile, activation rows outermost, so the first CTAs take the
// SMs the kernel before leaves free; each CTA waits (acquire) until min(done) covers its rows and reads n_live only
// then; the CTA that exits last waits for the kernel before (griddepcontrol.wait) and zeroes the words for the next
// launch. All words must be zero before the first launch. Requirements: every writer of done is resident when the
// product starts (it triggers its dependents at its start and is launched just before, with PDL; without PDL every
// word is final and nothing waits), and every launch of the writer is followed by exactly one gated product (else
// the words stay set). Same tiles, same mma sequence: the bits of prod_rows.
inline constexpr unsigned kRowsDone = 0x40000000u;
struct RowGate {
    unsigned* done = nullptr;
    int nwords = 0;
    unsigned* exits = nullptr;
};
// prod_rows on x16 rows (ncap > 32) behind a row gate (the default tile shape of prod_rows_tiles).
cudaError_t prod_rows_gated(const ProdMatrix& m, const uint16_t* x16, int ldx, float* y, int ldy, int ncap,
                            const int* n_live, cudaStream_t stream, bool pdl, const RowGate& gate);

// ---- Two-term NVFP4 activation rows (README "A4 rows"; src/nano option prompt_t4x2): an NVFP4 matrix as stored (K3
// fragment order, the decode product's bytes) on the FP4 tensor cores (kind::mxf4nvf4) against activation rows held
// as x = u (term 0 + term 1), each term an E2M1 code per value and an E4M3 scale per 16 values, u one f32 unit per row.
// Not the bits of prod(): a different sum. Every row still has the bits it has alone (its unit is its own), so where a
// chunk is cut never changes a value.
// An A4 row of K values (K % 256 == 0): per 64-value step 64 code bytes (lane t's 16 at 16 t: term 0's values
// 8t..8t+7 and 32+8t..39+8t, then term 1's), then per group of 4 steps 32 bytes of block scales (step s: term 0's 4,
// term 1's 4).
inline constexpr int a4_row_bytes(int K) { return K + K / 8; }

// x: 16-bit rows [n][K] (f16 true: f16 values, else bf16), row stride ldx elements (ldx % 8 == 0, 16-byte aligned)
// -> A4 rows q[n] (row stride ldq bytes, ldq >= a4_row_bytes(K), ldq % 16 == 0) and units u[n] = amax / 2,688 (1 for
// a zero row). K % 256 == 0, K <= 12,288. n as in prod_rows. One CTA per row; PDL-ready, graph-capturable.
cudaError_t prod_a4_quantize(bool f16, const uint16_t* x, int ldx, int K, uint8_t* q, int ldq, float* u, int ncap,
                             const int* n_live, cudaStream_t stream, bool pdl = true);

// y[i][0..M-1] = scale2 u[i] (W . (term 0 + term 1 of A4 row i)) for an NVFP4 matrix (m.fmt nvfp4; m.chains is not
// used: one sum over K), any ncap >= 1. Persistent tiles (tile_core.cuh kFP4x2); every shape gives the same bits.
// shape: 0 = default (7; 2 for K <= 768; 1 up to 256 rows), 1 = 128 x 128 (2 x 4 warps of 64 x 32, 4 stages, 2 K steps
// per barrier), 2 = the same with 5 stages, 1 step per barrier, 3 = 64 x 128 (2 x 4 warps of 32 x 32), 4 = 128 x 64 (4 x
// 2 warps of 32 x 32), 5 = 256 x 128 (4 x 2 warps of 64 x 64, 4 stages, 2 steps), 6 = shape 1 with 5 stages, 7 = shape 5
// with 1 step per barrier, 8 = shape 5 with 5 stages. PDL-ready, graph-capturable, no allocation.
cudaError_t prod_a4_rows(const ProdMatrix& m, const uint8_t* q, int ldq, const float* u, float* y, int ldy, int ncap,
                         const int* n_live, cudaStream_t stream, bool pdl = true, int shape = 0);

// The default launch shape prod() uses for this matrix and ncap (exposed for tests and sweeps).
ProdLaunch prod_default_launch(const ProdMatrix& m, int ncap);

// Host reference of the NVFP4 fragment order (design F1). codes [M][K/2] and scales [M][K/16] as stored in the
// checkpoint (row-major, two codes per byte, low nibble = even column) -> codes_f (M K / 2 bytes) and scales_f
// (M K / 16 bytes). M % 16 == 0, K % 256 == 0. The loader's GPU permutation must produce the same bytes.
void prod_nvfp4_layout(const uint8_t* codes, const uint8_t* scales, int M, int K, uint8_t* codes_f, uint8_t* scales_f);

}  // namespace fp4::kern
