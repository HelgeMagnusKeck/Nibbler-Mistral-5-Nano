// kernels.h - the Nano engine's own kernels besides the products (kern/prod) and the GDP core (kern/gdp): the
// three-stream residual (docs/nano/01), the sigmoid router and the latent MoE glue (04), the clamped squared ReLU
// (04, 05), the MTP head's norms (07), argmax, the hot head rows' gather. Attention is kern/dsa's. Simple and correct first. Plain launch functions:
// included by host C++ and by the .cu file (no result.h).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/kern/prod/k8.h"

namespace fp4::nano::k {

// One read: out = bf16(RMSNorm(bf16(a0 R0 + a1 R1 + a2 R2)) * w)   (01 4.2)
struct Read3 {
    float a0, a1, a2;
    const uint16_t* w;   // norm weight [3072] BF16
};
// One write: R[s] = bf16(u g[s] + R[s] k[s])   (01 4.3)
struct Write3 {
    float g0, g1, g2, k0, k1, k2;
};

// A read and the rows [n][3072] it fills.
struct ReadTo {
    Read3 r;
    uint16_t* out;
};

// prompt_t4x2 (lever 29): the A4 rows of the first read's output, written by the read itself: q [n] rows of ldq bytes
// (ldq % 16 == 0, >= kern::a4_row_bytes(3072)) and units u[n], the bytes kern::prod_a4_quantize gives for its bf16
// rows. keep16 false: the bf16 rows are not written (no reader but the NVFP4 product).
struct A4To {
    uint8_t* q = nullptr;
    int ldq = 0;
    float* u = nullptr;
    bool keep16 = true;
};

// prompt_a8 2 (lever 67): the int8 rows of the first read's output, written by the read itself: codes q [n] rows of
// ldq bytes (ldq >= 3072, % 16 == 0) in kern/prod's group order and the power-of-two scales s [n][96], the bytes
// kern::prod8g_quantize gives for its bf16 rows. keep16 false: the bf16 rows are not written (no reader but the K8
// product). A read takes an A4To or a Q8To, never both. The second read's rows (router8: the shortcut read, for the
// router and latent down) take a Q8To of their own, beside either form of the first's.
struct Q8To {
    int8_t* q = nullptr;
    int ldq = 0;
    float* s = nullptr;
    bool keep16 = true;
};

// reads() and write_read() of at most this many rows (and no A4 or int8 rows) spread each row over a cluster of 8 CTAs
// (lever 2: the same bits, shorter at decode's few rows). rw_cluster_rows(0) turns that off, (-1) restores kRw8Rows.
// Read at each launch, so a graph keeps the form it captured.
inline constexpr int kRw8Rows = 32;
void rw_cluster_rows(int rows);
// R [n][3][3072] BF16. ids device or mapped int32 [n]; table device-visible [vocab][3072].
cudaError_t embed(const uint16_t* table, const int32_t* ids, int n, uint16_t* R, cudaStream_t s);
// After embed(): row r of R takes the 3072 BF16 values at device address rows[r] in all three streams (0: unchanged).
// rows device memory [n].
cudaError_t media_rows(const uint64_t* rows, int n, uint16_t* R, cudaStream_t s);
cudaError_t read(const uint16_t* R, int n, Read3 r, uint16_t* out, cudaStream_t s);
// q[0 .. nr) (nr <= 2) in one pass over R: the bits of nr read()s. a4 / q8 (optional, at most one): q[0]'s rows also
// as A4 rows / int8 group rows; q8b (nr == 2): q[1]'s rows also as int8 group rows.
cudaError_t reads(const uint16_t* R, int n, const ReadTo* q, int nr, cudaStream_t s, const A4To* a4 = nullptr, const Q8To* q8 = nullptr,
                  const Q8To* q8b = nullptr);
// u = bf16(u1) (+ bf16(u2), summed in f32: the MoE's routed + shared, 04 4.4); u2 may be null.
cudaError_t write(uint16_t* R, int n, const float* u1, int ld1, const float* u2, int ld2, Write3 w, cudaStream_t s);
// write() and then the reads q[0 .. nr) (nr <= 2) of the streams it made, in one pass over R (not read back): the bits
// of write() followed by nr read()s.
cudaError_t write_read(uint16_t* R, int n, const float* u1, int ld1, const float* u2, int ld2, Write3 w, const ReadTo* q,
                       int nr, cudaStream_t s, const A4To* a4 = nullptr, const Q8To* q8 = nullptr, const Q8To* q8b = nullptr);

// Sums and RMSNorms of single-stream rows of 3072 (the MTP head's glue, docs/nano/07 section 4). Per row:
//   v = bf16(bf16(a) + bf16(b)) then bf16(v + c), every term optional (absent: no term; a lone c is used as it is);
//   sum = v; o1 = bf16(RMSNorm(v) * w1), o2 = bf16(RMSNorm(v) * w2), eps 1e-5 (each optional).
// c's row r is c + r ldc, or with c_rows: c + c_rows[r] ldc when c_rows[r] >= 0, else c2 + (-1 - c_rows[r]) ldc (an
// embedding gather, or rows from two buffers). c_rows device or mapped. Graph-capturable.
struct NormRows {
    const float* a = nullptr;      int lda = 0;
    const float* b = nullptr;      int ldb = 0;
    const uint16_t* c = nullptr;   int ldc = 0;
    const int32_t* c_rows = nullptr;
    const uint16_t* c2 = nullptr;
    uint16_t* sum = nullptr;       int lds = 0;
    const uint16_t* w1 = nullptr;  uint16_t* o1 = nullptr;  int ld1 = 0;
    const uint16_t* w2 = nullptr;  uint16_t* o2 = nullptr;  int ld2 = 0;
};
cudaError_t norm_rows(const NormRows& j, int n, cudaStream_t s);

// out[r][c] = bf16(relu(16 tanh(bf16(h) / 16))^2) (05 4), as f16 of that value when f16 (NVFP4 product rows).
cudaError_t sqrelu(const float* h, int ldh, int n, int cols, uint16_t* out, int ldo, bool f16, cudaStream_t s);

// Router (04 4.1): z [n][512] f32 -> ids [n][10], wts [n][10] (normalised unbiased sigmoids x 3.16; the choice by
// sigmoid + bias, ties to the lower expert).
cudaError_t route(const float* z, int n, const float* bias, int32_t* ids, float* wts, cudaStream_t s);
// out[p][c] = f16(bf16(x[rows[p]][c])) for p < npairs: the latent rows of each (token, expert) pair (rows null: row p).
cudaError_t gather_f16(const float* x, int ldx, int cols, const int32_t* rows, int npairs, uint16_t* out, cudaStream_t s);
// racc[r] = sum_k wts[r][k] bf16(y[slot[r*10 + k]]) (f32, k in order; slot null: y by pair, row r*10 + k); out[r] =
// RMSNorm(bf16(racc)) with lnorm, eps 1e-5, as bf16(bf16(x_hat) * w)   (04 4.2)
cudaError_t moe_combine(const float* y, const int32_t* slot, const float* wts, int n, const uint16_t* lnorm, uint16_t* out,
                        cudaStream_t s);
// Decode with moe_sparse (lever 3): moe_combine(y, identity, ...) of y = experts_w2_parts_sum(parts), without y: the same
// bits, one launch fewer. parts [n x 10][8][768] f32 by pair (moe_sparse.h).
cudaError_t moe_combine_parts(const float* parts, const float* wts, int n, const uint16_t* lnorm, uint16_t* out, cudaStream_t s);
// The same with y16[r*10 + k] = bf16(y) by pair (the value moe_combine reads, so the same bits; half the bytes).
cudaError_t moe_combine16(const uint16_t* y16, const float* wts, int n, const uint16_t* lnorm, uint16_t* out, cudaStream_t s);
// prompt_a8 2 (lever 29): moe_combine16, and out's rows also as the int8 codes and group scales kern::prod8g_quantize
// gives for them: q [n][768] (codes in group order), xs [n][24].
cudaError_t moe_combine16_g32(const uint16_t* y16, const float* wts, int n, const uint16_t* lnorm, uint16_t* out, int8_t* q,
                              float* xs, cudaStream_t s);

// out[r] = index of the largest logits[r][0..V) (ties: the lower index).
// Rows rows[i] (device) of a matrix with rows of K values -> dst rows 0 .. n-1: BF16 [*][K] (16-byte aligned rows),
// or K8 (k8.h fragment order and row scales; n % 16 == 0). Once at create (the MTP head's hot rows).
cudaError_t gather_rows16(const uint16_t* src, int K, const int32_t* rows, int n, uint16_t* dst, cudaStream_t s);
cudaError_t gather_rows8(const kern::K8Matrix& src, const int32_t* rows, int n, uint8_t* dst_w, float* dst_scale, cudaStream_t s);
cudaError_t argmax(const float* logits, int ld, int n, int V, int32_t* out, cudaStream_t s);
// argmax, and prob[r] = the softmax probability of that largest logit over the row's V values (1 / sum exp(l - max)):
// the MTP drafts' confidence (engine.cpp's draft depth policy). The same index as argmax().
cudaError_t argmax_p(const float* logits, int ld, int n, int V, int32_t* out, float* prob, cudaStream_t s);
// A launch without PDL that does nothing: it starts when everything before it on s has ended, so a PDL launch behind it
// overlaps only this. After every cudaGraphLaunch that no stream sync follows: what a PDL launch right behind a graph
// waits for is not documented, and a native Linux driver, unlike Windows and WSL, overlaps launches on a stream
// (issue #8, 2026-12-26).
cudaError_t after_graph(cudaStream_t s);
// out[i] = bf16(x[i]) (round to nearest even) for i < count: f32 rows kept as the bf16 values a reader rounds them to.
cudaError_t round_bf16(const float* x, size_t count, uint16_t* out, cudaStream_t s);

}  // namespace fp4::nano::k
