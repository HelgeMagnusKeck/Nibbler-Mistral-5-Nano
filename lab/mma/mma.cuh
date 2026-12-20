// mma.cuh - inline-PTX wrappers for the warp-level tensor-core instructions the engine's kernels are built from
// (sm_121a, PTX 9.5). Each wrapper is one instruction; the fragment layouts they expect are the ones proven on
// the GPU by lab/mma/mma_probe.cu and written out in lab/mma/README.md.
#pragma once
#include <cstdint>

namespace fp4::mma {

// ---- 16-bit inputs, FP32 accumulate: D = A(16x16) * B(16x8) + D ------------------------------------------
// a: 4 regs of 2 halves (row g / g+8, K 2t..2t+1 / 8+2t..9+2t), b: 2 regs (column g, K 2t.. / 8+2t..).
__device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// ---- NVFP4 x NVFP4: kind::mxf4nvf4, E2M1 codes 8 per register, one UE4M3 scale per 16 values of K -------
// D = (A(16x64) * SFA) * (B(64x8) * SFB) + D. Byte i of a scale register scales K 16i..16i+15.
// TIDA 0: lanes 4g (row g) and 4g+1 (row g+8) give the A scales, TIDA 1: lanes 4g+2, 4g+3. TIDB = t: lane 4g+t gives
// column g's scales. Byte selectors must be 0 at 4X.
template <int TIDA, int TIDB>
__device__ __forceinline__ void mma_nvf4(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], uint32_t sfa,
                                         uint32_t sfb) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, %12}, %11, {0, %13};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "r"(sfb), "n"(TIDA),
                   "n"(TIDB));
}

// The same with the thread selectors taken from registers (may change at run time).
__device__ __forceinline__ void mma_nvf4_sel(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], uint32_t sfa,
                                             uint16_t tida, uint32_t sfb, uint16_t tidb) {
    const uint16_t zero = 0;
    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%14, %12}, %11, {%14, %13};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "r"(sfb), "h"(tida),
                   "h"(tidb), "h"(zero));
}

// ---- E2M1 weights x E4M3 activations: kind::mxf8f6f4, one element per byte, K = 32 ---------------------------
// E2M1 sits in bits 5..2 of its byte. One UE8M0 scale per row of A and per column of B for all 32 values of K
// (scale_vec::1X, the only size this kind allows); the byte selector picks the byte of the scale register.
__device__ __forceinline__ void mma_mxf8_e2m1_e4m3_sel(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2],
                                                       uint32_t sfa, uint16_t bida, uint16_t tida, uint32_t sfb,
                                                       uint16_t bidb, uint16_t tidb) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12, %13}, %11, {%14, %15};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "r"(sfb), "h"(bida),
                   "h"(tida), "h"(bidb), "h"(tidb));
}

template <int BIDA, int TIDA, int BIDB, int TIDB>
__device__ __forceinline__ void mma_mxf8_e2m1_e4m3(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2],
                                                   uint32_t sfa, uint32_t sfb) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12, %13}, %11, {%14, %15};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "r"(sfb), "n"(BIDA),
                   "n"(TIDA), "n"(BIDB), "n"(TIDB));
}

// The same element types without scales (kind::f8f6f4), for comparison.
__device__ __forceinline__ void mma_f8f6f4_e2m1_e4m3(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e2m1.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// ---- E4M3 x E4M3, K = 32, three spellings of the same product (2026-12-09 rate question) ---------------------
// The sm_89 form without a kind, kind::f8f6f4 without scales, and kind::mxf8f6f4 with UE8M0 scales per 32 values.
__device__ __forceinline__ void mma_e4m3_plain(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// s8 x s8 -> s32 (the accumulators hold the s32 bits).
__device__ __forceinline__ void mma_s8(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    uint32_t r[4] = {__float_as_uint(d[0]), __float_as_uint(d[1]), __float_as_uint(d[2]), __float_as_uint(d[3])};
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(r[0]), "+r"(r[1]), "+r"(r[2]), "+r"(r[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    for (int i = 0; i < 4; ++i) d[i] = __uint_as_float(r[i]);
}

__device__ __forceinline__ void mma_f8f6f4_e4m3(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template <int BIDA, int TIDA, int BIDB, int TIDB>
__device__ __forceinline__ void mma_mxf8_e4m3(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], uint32_t sfa,
                                              uint32_t sfb) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12, %13}, %11, {%14, %15};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "r"(sfb), "n"(BIDA),
                   "n"(TIDA), "n"(BIDB), "n"(TIDB));
}

// ---- shared memory -> fragments ---------------------------------------------------------------------------------
// Four 8x8 matrices of 16-bit elements (= 8 rows x 16 bytes each). Lane l passes the row address for matrix l/8,
// row l%8. For a 16-row x 32-byte A tile: row = (l & 7) + 8 * ((l >> 3) & 1), byte = 16 * (l >> 4).
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem_row) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((uint32_t)__cvta_generic_to_shared(smem_row)));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], const void* smem_row) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"((uint32_t)__cvta_generic_to_shared(smem_row)));
}

// ---- conversions ------------------------------------------------------------------------------------------------
// One code byte (low byte of `codes`) to two f16: low nibble -> low half.
__device__ __forceinline__ uint32_t e2m1x2_to_f16x2(uint32_t codes) {
    uint32_t d;
    asm("{ .reg .b8 lo, hi; .reg .b16 h; cvt.u16.u32 h, %1; mov.b16 {lo, hi}, h; cvt.rn.f16x2.e2m1x2 %0, lo; }"
        : "=r"(d)
        : "r"(codes));
    return d;
}

// Two E4M3 bytes (low 16 bits of `v`) to two f16: low byte -> low half.
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t v) {
    uint32_t d;
    asm("{ .reg .b16 h; cvt.u16.u32 h, %1; cvt.rn.f16x2.e4m3x2 %0, h; }" : "=r"(d) : "r"(v));
    return d;
}

__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

}   // namespace fp4::mma
