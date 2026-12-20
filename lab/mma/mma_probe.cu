// mma_probe.cu - proves on this GPU what each tensor-core instruction of lab/mma/mma.cuh computes: which lane holds
// which element of A, B and C/D, the nibble order, which scale byte of which lane scales which block, the special
// values of E2M1/E4M3/UE4M3/UE8M0, and how the sums are rounded. Every expectation comes from a CPU emulation in this
// file; any mismatch ("CHECK ... FAIL") makes the program exit 1. Behaviour the manual leaves open is printed as OBS.
#include "lab/common/lab.h"
#include "lab/mma/mma.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace fp4::mma;

enum Kind : int { F16 = 0, BF16 = 1, NVF4 = 2, MXF8 = 3, F8F6F4 = 4 };
static const char* kName[] = {"f16 m16n8k16", "bf16 m16n8k16", "mxf4nvf4 m16n8k64", "mxf8f6f4 e2m1xe4m3 m16n8k32",
                              "f8f6f4 e2m1xe4m3 m16n8k32"};

// One warp's raw inputs, exactly as the lanes hand them to the instruction.
struct Probe {
    uint32_t a[32][4];
    uint32_t b[32][2];
    float c[32][4];
    uint32_t sfa[32], sfb[32];
    uint16_t sel[4];   // byte-id-a, thread-id-a, byte-id-b, thread-id-b
    uint16_t pad[2];
};
struct Out {
    float d[32][4];
};

// ------------------------------------------------------------------------------------------------ GPU side
template <int KIND>
__device__ __forceinline__ void run_one(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], uint32_t sfa,
                                        uint32_t sfb, const uint16_t* sel) {
    if constexpr (KIND == F16) mma_f16(d, a, b);
    else if constexpr (KIND == BF16) mma_bf16(d, a, b);
    else if constexpr (KIND == NVF4) mma_nvf4_sel(d, a, b, sfa, sel[1], sfb, sel[3]);
    else if constexpr (KIND == MXF8) mma_mxf8_e2m1_e4m3_sel(d, a, b, sfa, sel[0], sel[1], sfb, sel[2], sel[3]);
    else mma_f8f6f4_e2m1_e4m3(d, a, b);
}

template <int KIND>
__global__ void probe_kernel(const Probe* p, Out* o) {
    const Probe& q = p[blockIdx.x];
    const int l = threadIdx.x;
    uint32_t a[4] = {q.a[l][0], q.a[l][1], q.a[l][2], q.a[l][3]};
    uint32_t b[2] = {q.b[l][0], q.b[l][1]};
    float d[4] = {q.c[l][0], q.c[l][1], q.c[l][2], q.c[l][3]};
    uint16_t sel[4] = {q.sel[0], q.sel[1], q.sel[2], q.sel[3]};
    run_one<KIND>(d, a, b, q.sfa[l], q.sfb[l], sel);
    for (int i = 0; i < 4; ++i) o[blockIdx.x].d[l][i] = d[i];
}

// The same with the selectors as immediates in the instruction (the probe's sel[] is ignored).
template <int KIND, int S0, int S1, int S2, int S3>
__global__ void probe_imm_kernel(const Probe* p, Out* o) {
    const Probe& q = p[blockIdx.x];
    const int l = threadIdx.x;
    uint32_t a[4] = {q.a[l][0], q.a[l][1], q.a[l][2], q.a[l][3]};
    uint32_t b[2] = {q.b[l][0], q.b[l][1]};
    float d[4] = {q.c[l][0], q.c[l][1], q.c[l][2], q.c[l][3]};
    if constexpr (KIND == NVF4) mma_nvf4<S1, S3>(d, a, b, q.sfa[l], q.sfb[l]);
    else mma_mxf8_e2m1_e4m3<S0, S1, S2, S3>(d, a, b, q.sfa[l], q.sfb[l]);
    for (int i = 0; i < 4; ++i) o[blockIdx.x].d[l][i] = d[i];
}

// ldmatrix: a 16x32-byte A tile and an 8x32-byte B tile, staged with a padded row stride of 48 bytes.
__global__ void ldm_kernel(const uint8_t* ta, const uint8_t* tb, uint32_t* oa, uint32_t* ob) {
    __shared__ alignas(16) uint8_t sa[16 * 48];
    __shared__ alignas(16) uint8_t sb[8 * 48];
    const int l = threadIdx.x;
    for (int i = l; i < 16 * 32; i += 32) sa[(i / 32) * 48 + i % 32] = ta[i];
    for (int i = l; i < 8 * 32; i += 32) sb[(i / 32) * 48 + i % 32] = tb[i];
    __syncwarp();
    uint32_t r[4], q[2];
    ldmatrix_x4(r, sa + ((l & 7) + 8 * ((l >> 3) & 1)) * 48 + 16 * (l >> 4));
    ldmatrix_x2(q, sb + (l & 7) * 48 + 16 * ((l >> 3) & 1));
    for (int i = 0; i < 4; ++i) oa[l * 4 + i] = r[i];
    for (int i = 0; i < 2; ++i) ob[l * 2 + i] = q[i];
}

__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ uint32_t word_of(const uint4& v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

// Y[R][8] = W[R][K] * X[8][K]^T with W and X in the checkpoint's NVFP4 storage: codes [rows][K/2] (value 2j in the low
// nibble of byte j), scales [rows][K/16]. One warp per 16 rows. Codes: four 4-byte loads per lane and mma. Scales:
// one 16-byte load per lane serves 8 steps of A (thread-id-a alternates) and 16 steps of B (thread-id-b 0..3).
// FRAG: the codes come pre-permuted in fragment order, one 16-byte load per lane and mma.
template <bool FRAG>
__global__ void gemv_nvf4(const uint8_t* W, const uint8_t* SW, const uint8_t* X, const uint8_t* SX, float* Y, int R, int K) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, l = threadIdx.x & 31, g = l >> 2, t = l & 3;
    const int r0 = warp * 16;
    if (r0 >= R) return;
    const int KB = K / 2, KS = K / 16, steps = K / 64;
    float d[4] = {0, 0, 0, 0};
    for (int s0 = 0; s0 < steps; s0 += 16) {
        const uint4 sb4 = *reinterpret_cast<const uint4*>(SX + g * KS + 4 * s0 + 16 * t);
        const uint8_t* sw = SW + (size_t)(r0 + g + 8 * (t & 1)) * KS + 4 * s0 + 16 * (t >> 1);
        const uint4 sa4[2] = {*reinterpret_cast<const uint4*>(sw), *reinterpret_cast<const uint4*>(sw + 32)};
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int s = s0 + j;
            uint32_t a[4];
            if constexpr (FRAG) {
                const uint4 v = *reinterpret_cast<const uint4*>(W + ((size_t)(warp * steps + s) * 32 + l) * 16);
                a[0] = v.x, a[1] = v.y, a[2] = v.z, a[3] = v.w;
            } else {
                const uint8_t* w = W + (size_t)(r0 + g) * KB + 32 * s + 4 * t;
                a[0] = ld32(w), a[1] = ld32(w + 8 * (size_t)KB), a[2] = ld32(w + 16), a[3] = ld32(w + 8 * (size_t)KB + 16);
            }
            const uint8_t* x = X + g * KB + 32 * s + 4 * t;
            const uint32_t b[2] = {ld32(x), ld32(x + 16)};
            mma_nvf4_sel(d, a, b, word_of(sa4[j / 8], j % 4), (uint16_t)((j % 8) / 4), word_of(sb4, j % 4),
                         (uint16_t)(j / 4));
        }
    }
    Y[(r0 + g) * 8 + 2 * t] = d[0];
    Y[(r0 + g) * 8 + 2 * t + 1] = d[1];
    Y[(r0 + g + 8) * 8 + 2 * t] = d[2];
    Y[(r0 + g + 8) * 8 + 2 * t + 1] = d[3];
}

// ------------------------------------------------------------------------------------------------ number formats
static const double kE2M1[16] = {0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6};
static double e2m1v(uint32_t c) { return kE2M1[c & 15]; }
static double e4m3v(uint32_t b) {
    b &= 0xFF;
    if ((b & 0x7F) == 0x7F) return NAN;
    const int e = (b >> 3) & 15, m = b & 7;
    const double v = e ? std::ldexp(8 + m, e - 10) : std::ldexp(m, -9);
    return (b & 0x80) ? -v : v;
}
static double ue4m3v(uint32_t b) { return e4m3v(b & 0x7F); }   // only 0x00..0x7E are asserted; 0x80+ is observed
static double ue8m0v(uint32_t b) { return (b & 0xFF) == 0xFF ? NAN : std::ldexp(1.0, (int)(b & 0xFF) - 127); }
static double f16v(uint32_t h) {
    const int s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    double v = e == 31 ? (m ? NAN : INFINITY) : e == 0 ? std::ldexp(m, -24) : std::ldexp(1024 + m, e - 25);
    return s ? -v : v;
}
static double bf16v(uint32_t h) {
    uint32_t u = (h & 0xFFFF) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static uint32_t f16_of(double v) {   // v must be representable
    const uint32_t sg = std::signbit(v) ? 0x8000u : 0u;
    const double a = std::fabs(v);
    uint32_t h = sg;
    if (std::isinf(a)) h |= 0x7C00;
    else if (a != 0) {
        int e;
        const double m = std::frexp(a, &e);   // a = m * 2^e, m in [0.5, 1)
        if (e + 14 >= 1) h |= (uint32_t)(e + 14) << 10 | (uint32_t)(m * 2048 - 1024);
        else h |= (uint32_t)std::ldexp(a, 24);
    }
    if (f16v(h) != v) {
        std::printf("f16_of(%g): not representable\n", v);
        std::exit(1);
    }
    return h;
}
static uint32_t bf16_of(double v) {
    float f = (float)v;
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if (bf16v(u >> 16) != v && !std::isnan(v)) {
        std::printf("bf16_of(%g): not representable\n", v);
        std::exit(1);
    }
    return u >> 16;
}
static int e2m1_of(double v) {
    for (int c = 0; c < 16; ++c)
        if (kE2M1[c] == v && std::signbit(kE2M1[c]) == std::signbit(v)) return c;
    return -1;
}
static int e4m3_of(double v) {
    for (int b = 0; b < 256; ++b)
        if (e4m3v(b) == v && std::signbit(e4m3v(b)) == std::signbit(v)) return b;
    return -1;
}
static uint32_t bits_of(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

// ------------------------------------------------------------------------------------------------ the manual's layout
struct Geo {
    int K, bits, epr;
};
static Geo geo(int kind) {
    switch (kind) {
    case F16:
    case BF16: return {16, 16, 2};
    case NVF4: return {64, 4, 8};
    default: return {32, 8, 4};
    }
}
// A: lane (g, t), register r, element slot e (low bits first) -> row, k
static void a_pos(int kind, int lane, int r, int e, int& row, int& k) {
    const Geo G = geo(kind);
    row = (lane >> 2) + 8 * (r & 1);
    k = G.epr * (lane & 3) + e + (G.K / 2) * (r >> 1);
}
static void b_pos(int kind, int lane, int r, int e, int& k, int& col) {
    const Geo G = geo(kind);
    col = lane >> 2;
    k = G.epr * (lane & 3) + e + (G.K / 2) * r;
}
static void d_pos(int lane, int i, int& row, int& col) {
    row = (lane >> 2) + 8 * (i >> 1);
    col = 2 * (lane & 3) + (i & 1);
}
static uint32_t getf(uint32_t w, int e, int bits) { return (w >> (e * bits)) & (bits == 32 ? ~0u : ((1u << bits) - 1)); }
static void setf(uint32_t& w, int e, int bits, uint32_t v) {
    const uint32_t m = ((1u << bits) - 1) << (e * bits);
    w = (w & ~m) | ((v << (e * bits)) & m);
}

struct Logical {
    uint32_t A[16][64];   // element codes
    uint32_t B[64][8];
    float C[16][8];
};
static void pack(int kind, const Logical& L, Probe& p) {
    const Geo G = geo(kind);
    for (int l = 0; l < 32; ++l) {
        for (int r = 0; r < 4; ++r)
            for (int e = 0; e < G.epr; ++e) {
                int row, k;
                a_pos(kind, l, r, e, row, k);
                setf(p.a[l][r], e, G.bits, L.A[row][k]);
            }
        for (int r = 0; r < 2; ++r)
            for (int e = 0; e < G.epr; ++e) {
                int k, col;
                b_pos(kind, l, r, e, k, col);
                setf(p.b[l][r], e, G.bits, L.B[k][col]);
            }
        for (int i = 0; i < 4; ++i) {
            int row, col;
            d_pos(l, i, row, col);
            p.c[l][i] = L.C[row][col];
        }
    }
}
static void unpack(int kind, const Probe& p, Logical& L) {
    const Geo G = geo(kind);
    std::memset(&L, 0, sizeof L);
    for (int l = 0; l < 32; ++l) {
        for (int r = 0; r < 4; ++r)
            for (int e = 0; e < G.epr; ++e) {
                int row, k;
                a_pos(kind, l, r, e, row, k);
                L.A[row][k] = getf(p.a[l][r], e, G.bits);
            }
        for (int r = 0; r < 2; ++r)
            for (int e = 0; e < G.epr; ++e) {
                int k, col;
                b_pos(kind, l, r, e, k, col);
                L.B[k][col] = getf(p.b[l][r], e, G.bits);
            }
        for (int i = 0; i < 4; ++i) {
            int row, col;
            d_pos(l, i, row, col);
            L.C[row][col] = p.c[l][i];
        }
    }
}
static double elA(int kind, uint32_t c) {
    switch (kind) {
    case F16: return f16v(c);
    case BF16: return bf16v(c);
    case NVF4: return e2m1v(c);
    default: return e2m1v((c >> 2) & 15);   // E2M1 in bits 5..2 of its byte; bits 7,6,1,0 are padding
    }
}
static double elB(int kind, uint32_t c) {
    switch (kind) {
    case F16: return f16v(c);
    case BF16: return bf16v(c);
    case NVF4: return e2m1v(c);
    default: return e4m3v(c);
    }
}
// Scales: A rows g and g+8 come from lanes 4g+2*tida and 4g+2*tida+1; column n's from lane 4n+tidb.
static double sfa_of(int kind, const Probe& p, int row, int k) {
    const int lane = 4 * (row & 7) + 2 * p.sel[1] + (row >> 3);
    if (kind == NVF4) return ue4m3v(p.sfa[lane] >> (8 * (k / 16)));
    if (kind == MXF8) return ue8m0v(p.sfa[lane] >> (8 * p.sel[0]));
    return 1;
}
static double sfb_of(int kind, const Probe& p, int k, int col) {
    const int lane = 4 * col + p.sel[3];
    if (kind == NVF4) return ue4m3v(p.sfb[lane] >> (8 * (k / 16)));
    if (kind == MXF8) return ue8m0v(p.sfb[lane] >> (8 * p.sel[2]));
    return 1;
}
struct Expect {
    double d[16][8], sabs[16][8];
};
static void emulate(int kind, const Probe& p, Expect& E) {
    Logical L;
    unpack(kind, p, L);
    const int K = geo(kind).K;
    for (int row = 0; row < 16; ++row)
        for (int col = 0; col < 8; ++col) {
            double s = L.C[row][col], a = std::fabs(s);
            for (int k = 0; k < K; ++k) {
                const double x = elA(kind, L.A[row][k]) * sfa_of(kind, p, row, k) * elB(kind, L.B[k][col]) *
                                 sfb_of(kind, p, k, col);
                s += x;
                a += std::fabs(x);
            }
            E.d[row][col] = s;
            E.sabs[row][col] = a;
        }
}

// ------------------------------------------------------------------------------------------------ running and checking
static int g_fail = 0;

template <int KIND>
static void launch(const Probe* dp, Out* dout, int n) {
    probe_kernel<KIND><<<n, 32>>>(dp, dout);
}
static std::vector<Out> run(int kind, const std::vector<Probe>& P, void (*imm)(const Probe*, Out*, int) = nullptr) {
    Probe* dp;
    Out* dout;
    const int n = (int)P.size();
    CK(cudaMalloc(&dp, sizeof(Probe) * n));
    CK(cudaMalloc(&dout, sizeof(Out) * n));
    CK(cudaMemcpy(dp, P.data(), sizeof(Probe) * n, cudaMemcpyHostToDevice));
    if (imm) imm(dp, dout, n);
    else switch (kind) {
        case F16: launch<F16>(dp, dout, n); break;
        case BF16: launch<BF16>(dp, dout, n); break;
        case NVF4: launch<NVF4>(dp, dout, n); break;
        case MXF8: launch<MXF8>(dp, dout, n); break;
        default: launch<F8F6F4>(dp, dout, n); break;
        }
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<Out> O(n);
    CK(cudaMemcpy(O.data(), dout, sizeof(Out) * n, cudaMemcpyDeviceToHost));
    CK(cudaFree(dp));
    CK(cudaFree(dout));
    return O;
}
static float gpu_at(const Out& o, int row, int col) {
    const int lane = 4 * (row & 7) + col / 2, i = 2 * (row >> 3) + (col & 1);
    return o.d[lane][i];
}

struct Stats {
    long n = 0, bitexact = 0;
    double maxrel = 0;
};
// exact: the GPU float must equal the emulated value rounded to float (NaN must meet NaN).
// otherwise: |gpu - exact| <= tol * (sum of |products| + |c|).
static int compare(int kind, const char* what, const std::vector<Probe>& P, const std::vector<Out>& O, bool exact,
                   double tol = 0, Stats* st = nullptr, bool quiet = false) {
    int bad = 0;
    Expect E;
    for (size_t i = 0; i < P.size(); ++i) {
        emulate(kind, P[i], E);
        for (int row = 0; row < 16; ++row)
            for (int col = 0; col < 8; ++col) {
                const double want = E.d[row][col];
                const float got = gpu_at(O[i], row, col);
                bool ok;
                if (std::isnan(want) || std::isnan(got)) ok = std::isnan(want) && std::isnan(got);
                else if (exact) ok = (float)want == got;
                else {
                    const double err = std::fabs((double)got - want), rel = err / (E.sabs[row][col] + 1e-300);
                    ok = err <= tol * E.sabs[row][col] || (float)want == got;
                    if (st) {
                        st->maxrel = std::max(st->maxrel, (float)want == got ? 0.0 : rel);
                    }
                }
                if (st) {
                    st->n++;
                    if (bits_of((float)want) == bits_of(got) || (std::isnan(want) && std::isnan(got))) st->bitexact++;
                }
                if (!ok) {
                    if (bad < 4 && !quiet)
                        std::printf("  mismatch %s probe %zu row %d col %d: gpu %.9g expected %.9g\n", what, i, row, col,
                                    got, want);
                    ++bad;
                }
            }
    }
    return bad;
}
static void check(int kind, const char* what, int probes, int bad) {
    std::printf("CHECK %-28s %-40s %6d probes  %s (%d mismatching outputs)\n", kName[kind], what, probes,
                bad ? "FAIL" : "ok", bad);
    if (bad) g_fail = 1;
}
static void obs(int kind, const std::string& s) { std::printf("OBS   %-28s %s\n", kind >= 0 ? kName[kind] : "", s.c_str()); }

// Codes for the value 1.0 as element of A / B and unit scale registers.
static uint32_t oneA(int kind) { return kind == F16 ? 0x3C00 : kind == BF16 ? 0x3F80 : kind == NVF4 ? 2 : 2 << 2; }
static uint32_t oneB(int kind) { return kind == F16 ? 0x3C00 : kind == BF16 ? 0x3F80 : kind == NVF4 ? 2 : 0x38; }
static uint32_t unit_scale(int kind) { return kind == NVF4 ? 0x38383838u : kind == MXF8 ? 0x7F7F7F7Fu : 0; }
static uint32_t codeA(int kind, double v) {
    switch (kind) {
    case F16: return f16_of(v);
    case BF16: return bf16_of(v);
    case NVF4: return (uint32_t)e2m1_of(v);
    default: return (uint32_t)e2m1_of(v) << 2;
    }
}
static uint32_t codeB(int kind, double v) {
    switch (kind) {
    case F16: return f16_of(v);
    case BF16: return bf16_of(v);
    case NVF4: return (uint32_t)e2m1_of(v);
    default: return (uint32_t)e4m3_of(v);
    }
}
static Probe blank(int kind) {
    Probe p;
    std::memset(&p, 0, sizeof p);
    for (int l = 0; l < 32; ++l) p.sfa[l] = p.sfb[l] = unit_scale(kind);
    return p;
}
static Logical blank_logical() {
    Logical L;
    std::memset(&L, 0, sizeof L);
    return L;
}

static std::mt19937_64 rng(20261207);
static uint32_t rnd(uint32_t n) { return (uint32_t)(rng() % n); }

// Random element codes over the whole useful range of each format.
static uint32_t rand_codeA(int kind) {
    switch (kind) {
    case F16: return (rnd(2) << 15) | ((8 + rnd(15)) << 10) | rnd(1024);   // 2^-7 .. 2^8
    case BF16: return (rnd(2) << 15) | ((120 + rnd(15)) << 7) | rnd(128);
    case NVF4: return rnd(16);
    default: return rnd(16) << 2;
    }
}
static uint32_t rand_codeB(int kind) {
    switch (kind) {
    case F16:
    case BF16:
    case NVF4: return rand_codeA(kind);
    default: {
        uint32_t b;
        do b = rnd(256);
        while ((b & 0x7F) == 0x7F);
        return b;
    }
    }
}
static uint32_t rand_scale(int kind) {
    uint32_t w = 0;
    for (int i = 0; i < 4; ++i) w |= (kind == NVF4 ? 1 + rnd(126) : 0x70 + rnd(31)) << (8 * i);
    return kind == NVF4 || kind == MXF8 ? w : 0;
}
static Probe rand_probe(int kind) {
    Logical L = blank_logical();
    const int K = geo(kind).K;
    for (int r = 0; r < 16; ++r)
        for (int k = 0; k < K; ++k) L.A[r][k] = rand_codeA(kind);
    for (int k = 0; k < K; ++k)
        for (int c = 0; c < 8; ++c) L.B[k][c] = rand_codeB(kind);
    for (int r = 0; r < 16; ++r)
        for (int c = 0; c < 8; ++c) L.C[r][c] = (float)std::ldexp((double)(int)rnd(2001) - 1000, (int)rnd(8) - 4);
    Probe p = blank(kind);
    pack(kind, L, p);
    for (int l = 0; l < 32; ++l) p.sfa[l] = rand_scale(kind), p.sfb[l] = rand_scale(kind);
    if (kind == NVF4) p.sel[1] = (uint16_t)rnd(2), p.sel[3] = (uint16_t)rnd(4);
    if (kind == MXF8) p.sel[0] = (uint16_t)rnd(4), p.sel[1] = (uint16_t)rnd(2), p.sel[2] = (uint16_t)rnd(4), p.sel[3] = (uint16_t)rnd(4);
    return p;
}

// ------------------------------------------------------------------------------------------------ the checks
static void check_layouts(int kind) {
    const Geo G = geo(kind);
    // 1. A one-hot at every (lane, register, slot), B all ones: lights one row, all columns.
    std::vector<Probe> P;
    for (int l = 0; l < 32; ++l)
        for (int r = 0; r < 4; ++r)
            for (int e = 0; e < G.epr; ++e) {
                Probe p = blank(kind);
                setf(p.a[l][r], e, G.bits, oneA(kind));
                for (int q = 0; q < 32; ++q)
                    for (int s = 0; s < 2; ++s)
                        for (int f = 0; f < G.epr; ++f) setf(p.b[q][s], f, G.bits, oneB(kind));
                P.push_back(p);
            }
    check(kind, "A one-hot -> row (B ones)", (int)P.size(), compare(kind, "A1", P, run(kind, P), true));
    // 2. B one-hot, A all ones: lights one column.
    P.clear();
    for (int l = 0; l < 32; ++l)
        for (int r = 0; r < 2; ++r)
            for (int e = 0; e < G.epr; ++e) {
                Probe p = blank(kind);
                setf(p.b[l][r], e, G.bits, oneB(kind));
                for (int q = 0; q < 32; ++q)
                    for (int s = 0; s < 4; ++s)
                        for (int f = 0; f < G.epr; ++f) setf(p.a[q][s], f, G.bits, oneA(kind));
                P.push_back(p);
            }
    check(kind, "B one-hot -> column (A ones)", (int)P.size(), compare(kind, "B1", P, run(kind, P), true));
    // 3. K pairing: A one-hot against B whose column n holds bit n of k (column 6 all ones), and the mirror.
    P.clear();
    {
        Logical L = blank_logical();
        for (int k = 0; k < G.K; ++k) {
            for (int n = 0; n < 6; ++n) L.B[k][n] = ((k >> n) & 1) ? oneB(kind) : 0;
            L.B[k][6] = oneB(kind);
        }
        Probe base = blank(kind);
        pack(kind, L, base);
        for (int l = 0; l < 32; ++l)
            for (int r = 0; r < 4; ++r)
                for (int e = 0; e < G.epr; ++e) {
                    Probe p = base;
                    std::memset(p.a, 0, sizeof p.a);
                    setf(p.a[l][r], e, G.bits, oneA(kind));
                    P.push_back(p);
                }
    }
    {
        Logical L = blank_logical();
        for (int k = 0; k < G.K; ++k) {
            for (int m = 0; m < 6; ++m) L.A[m][k] = ((k >> m) & 1) ? oneA(kind) : 0;
            L.A[6][k] = oneA(kind);
        }
        Probe base = blank(kind);
        pack(kind, L, base);
        for (int l = 0; l < 32; ++l)
            for (int r = 0; r < 2; ++r)
                for (int e = 0; e < G.epr; ++e) {
                    Probe p = base;
                    std::memset(p.b, 0, sizeof p.b);
                    setf(p.b[l][r], e, G.bits, oneB(kind));
                    P.push_back(p);
                }
    }
    check(kind, "K pairing of A and B (binary K code)", (int)P.size(), compare(kind, "K", P, run(kind, P), true));
    // 4. C passes to D in the same places (A = B = 0).
    P.clear();
    for (int i = 0; i < 8; ++i) {
        Probe p = blank(kind);
        for (int l = 0; l < 32; ++l)
            for (int j = 0; j < 4; ++j) p.c[l][j] = (float)(rnd(100000) + 1) * (rnd(2) ? 1 : -1);
        P.push_back(p);
    }
    check(kind, "C -> D positions (A = B = 0)", (int)P.size(), compare(kind, "C", P, run(kind, P), true));
}

// Small dyadic values with unit-ish scales: every sum is exact in FP32, so the GPU has to match bit for bit.
static void check_exact_random(int kind) {
    std::vector<Probe> P;
    const int K = geo(kind).K;
    for (int i = 0; i < 300; ++i) {
        Logical L = blank_logical();
        for (int r = 0; r < 16; ++r)
            for (int k = 0; k < K; ++k)
                L.A[r][k] = kind == NVF4 || kind == MXF8 || kind == F8F6F4 ? rand_codeA(kind)
                                                                           : codeA(kind, (double)((int)rnd(17) - 8) / 4);
        for (int k = 0; k < K; ++k)
            for (int c = 0; c < 8; ++c) {
                if (kind == NVF4) L.B[k][c] = rnd(16);
                else if (kind == MXF8 || kind == F8F6F4) L.B[k][c] = (uint32_t)e4m3_of((double)((int)rnd(33) - 16) / 4);
                else L.B[k][c] = codeB(kind, (double)((int)rnd(17) - 8) / 4);
            }
        for (int r = 0; r < 16; ++r)
            for (int c = 0; c < 8; ++c) L.C[r][c] = (float)((int)rnd(2001) - 1000);
        Probe p = blank(kind);
        pack(kind, L, p);
        for (int l = 0; l < 32; ++l) {
            uint32_t wa = 0, wb = 0;
            for (int j = 0; j < 4; ++j) {
                if (kind == NVF4) wa |= (0x30 + 8 * rnd(4)) << (8 * j), wb |= (0x30 + 8 * rnd(4)) << (8 * j);
                if (kind == MXF8) wa |= (0x7E + rnd(4)) << (8 * j), wb |= (0x7E + rnd(4)) << (8 * j);
            }
            if (kind == NVF4 || kind == MXF8) p.sfa[l] = wa, p.sfb[l] = wb;
        }
        if (kind == NVF4) p.sel[1] = (uint16_t)rnd(2), p.sel[3] = (uint16_t)rnd(4);
        if (kind == MXF8) p.sel[0] = (uint16_t)rnd(4), p.sel[1] = (uint16_t)rnd(2), p.sel[2] = (uint16_t)rnd(4), p.sel[3] = (uint16_t)rnd(4);
        P.push_back(p);
    }
    check(kind, "random, exact small values", (int)P.size(), compare(kind, "X", P, run(kind, P), true));
}

// Full-range random data: the GPU sum against the exact (double) sum. Also: does column 0 keep its bits when the
// other seven columns change, and do two runs give the same bits?
static void check_random(int kind) {
    std::vector<Probe> P, Q;
    for (int i = 0; i < 1500; ++i) P.push_back(rand_probe(kind));
    Stats st;
    std::vector<Out> O = run(kind, P);
    const int bad = compare(kind, "R", P, O, false, 1e-6, &st);
    check(kind, "random full range, |err| <= 1e-6 sum|p|", (int)P.size(), bad);
    char buf[256];
    std::snprintf(buf, sizeof buf, "random: %.2f%% of %ld outputs equal fl32(exact sum); max |err|/sum|p| = %.3g (= %.2f x 2^-24)",
                  100.0 * st.bitexact / st.n, st.n, st.maxrel, st.maxrel * 16777216.0);
    obs(kind, buf);
    // column independence: re-randomise B (and B scales) of columns 1..7
    for (const Probe& p0 : P) {
        Probe p = p0;
        const Probe r = rand_probe(kind);
        for (int l = 4; l < 32; ++l) {
            p.b[l][0] = r.b[l][0], p.b[l][1] = r.b[l][1];
            if (kind == NVF4 || kind == MXF8) p.sfb[l] = r.sfb[l];
        }
        if (kind == NVF4 || kind == MXF8) {   // column 0's scale lane must keep its word; others free
            for (int l = 0; l < 4; ++l)
                if (l != p.sel[3]) p.sfb[l] = r.sfb[l];
        }
        Q.push_back(p);
    }
    const std::vector<Out> OQ = run(kind, Q), O2 = run(kind, P);
    long diff = 0, nondet = 0, n = 0;
    for (size_t i = 0; i < P.size(); ++i) {
        for (int row = 0; row < 16; ++row) {
            ++n;
            if (bits_of(gpu_at(O[i], row, 0)) != bits_of(gpu_at(OQ[i], row, 0))) ++diff;
        }
        for (int l = 0; l < 32; ++l)
            for (int j = 0; j < 4; ++j)
                if (bits_of(O[i].d[l][j]) != bits_of(O2[i].d[l][j])) ++nondet;
    }
    std::snprintf(buf, sizeof buf, "column 0 bits changed by other columns: %ld of %ld; outputs differing between two runs: %ld",
                  diff, n, nondet);
    obs(kind, buf);
    if (kind != F16 && kind != BF16) {   // also the mirror: row 0 when the other rows change
        std::vector<Probe> Rw;
        for (const Probe& p0 : P) {
            Probe p = p0;
            const Probe r = rand_probe(kind);
            for (int l = 0; l < 32; ++l)
                for (int j = 0; j < 4; ++j)
                    if (!((l >> 2) == 0 && (j & 1) == 0)) p.a[l][j] = r.a[l][j];   // keep row 0 (lanes 0..3, regs 0, 2)
            Rw.push_back(p);
        }
        const std::vector<Out> OR = run(kind, Rw);
        long dr = 0;
        for (size_t i = 0; i < P.size(); ++i)
            for (int col = 0; col < 8; ++col)
                if (bits_of(gpu_at(O[i], 0, col)) != bits_of(gpu_at(OR[i], 0, col))) ++dr;
        std::snprintf(buf, sizeof buf, "row 0 bits changed by other rows (same scales): %ld of %zu", dr, P.size() * 8);
        obs(kind, buf);
    }
}

// Which lane and which byte of the scale registers scales which row/column and which block of K.
static void check_scale_maps(int kind) {
    std::vector<Probe> P;
    const int K = geo(kind).K;
    const uint32_t nanw = kind == NVF4 ? 0x7F7F7F7Fu : 0xFFFFFFFFu;   // lanes that must not be read
    const uint32_t two = kind == NVF4 ? 0x40 : 0x80;
    const int nb = kind == NVF4 ? 1 : 4;   // byte-id values to try
    // A side: chunk c holds the value 0.5, 1, 2 or 4 so that the output tells which chunk a doubled byte hit.
    for (int bida = 0; bida < nb; ++bida)
        for (int tida = 0; tida < 2; ++tida)
            for (int lane = 0; lane < 32; ++lane)
                for (int byte = 0; byte < 4; ++byte) {
                    Logical L = blank_logical();
                    static const double vv[4] = {0.5, 1, 2, 4};
                    for (int r = 0; r < 16; ++r)
                        for (int k = 0; k < K; ++k) L.A[r][k] = codeA(kind, vv[(k * 4) / K]);
                    for (int k = 0; k < K; ++k)
                        for (int c = 0; c < 8; ++c) L.B[k][c] = oneB(kind);
                    Probe p = blank(kind);
                    pack(kind, L, p);
                    for (int l = 0; l < 32; ++l) {
                        const bool selected = (l & 3) >> 1 == tida;
                        uint32_t w = selected ? unit_scale(kind) : nanw;
                        if (kind == MXF8 && selected) w = (nanw & ~(0xFFu << (8 * bida))) | (0x7Fu << (8 * bida));
                        p.sfa[l] = w;
                    }
                    setf(p.sfa[lane], byte, 8, two);
                    p.sel[0] = (uint16_t)bida, p.sel[1] = (uint16_t)tida;
                    P.push_back(p);
                }
    check(kind, "A scale: lane/byte -> row/block (sel)", (int)P.size(), compare(kind, "SA", P, run(kind, P), true));
    P.clear();
    for (int bidb = 0; bidb < nb; ++bidb)
        for (int tidb = 0; tidb < 4; ++tidb)
            for (int lane = 0; lane < 32; ++lane)
                for (int byte = 0; byte < 4; ++byte) {
                    Logical L = blank_logical();
                    static const double vv[4] = {0.5, 1, 2, 4};
                    for (int r = 0; r < 16; ++r)
                        for (int k = 0; k < K; ++k) L.A[r][k] = oneA(kind);
                    for (int k = 0; k < K; ++k)
                        for (int c = 0; c < 8; ++c) L.B[k][c] = codeB(kind, vv[(k * 4) / K]);
                    Probe p = blank(kind);
                    pack(kind, L, p);
                    for (int l = 0; l < 32; ++l) {
                        const bool selected = (l & 3) == tidb;
                        uint32_t w = selected ? unit_scale(kind) : nanw;
                        if (kind == MXF8 && selected) w = (nanw & ~(0xFFu << (8 * bidb))) | (0x7Fu << (8 * bidb));
                        p.sfb[l] = w;
                    }
                    setf(p.sfb[lane], byte, 8, two);
                    p.sel[2] = (uint16_t)bidb, p.sel[3] = (uint16_t)tidb;
                    P.push_back(p);
                }
    check(kind, "B scale: lane/byte -> col/block (sel)", (int)P.size(), compare(kind, "SB", P, run(kind, P), true));
}

template <int KIND, int S0, int S1, int S2, int S3>
static void imm_launch(const Probe* dp, Out* dout, int n) {
    probe_imm_kernel<KIND, S0, S1, S2, S3><<<n, 32>>>(dp, dout);
}
// Selectors written into the instruction as constants must behave like the same values in registers.
static void check_imm(int kind) {
    struct V {
        int s[4];
        void (*f)(const Probe*, Out*, int);
    };
    std::vector<V> vs;
    if (kind == NVF4)
        vs = {{{0, 0, 0, 0}, imm_launch<NVF4, 0, 0, 0, 0>}, {{0, 1, 0, 0}, imm_launch<NVF4, 0, 1, 0, 0>},
              {{0, 0, 0, 1}, imm_launch<NVF4, 0, 0, 0, 1>}, {{0, 1, 0, 2}, imm_launch<NVF4, 0, 1, 0, 2>},
              {{0, 0, 0, 3}, imm_launch<NVF4, 0, 0, 0, 3>}, {{0, 1, 0, 3}, imm_launch<NVF4, 0, 1, 0, 3>}};
    else
        vs = {{{0, 0, 0, 0}, imm_launch<MXF8, 0, 0, 0, 0>}, {{1, 1, 2, 3}, imm_launch<MXF8, 1, 1, 2, 3>},
              {{3, 0, 1, 2}, imm_launch<MXF8, 3, 0, 1, 2>}, {{2, 1, 3, 1}, imm_launch<MXF8, 2, 1, 3, 1>}};
    int bad = 0, n = 0;
    for (const V& v : vs) {
        std::vector<Probe> P;
        for (int i = 0; i < 100; ++i) {
            Probe p = rand_probe(kind);
            for (int j = 0; j < 4; ++j) p.sel[j] = (uint16_t)v.s[j];
            P.push_back(p);
        }
        const std::vector<Out> Oi = run(kind, P, v.f), Or = run(kind, P);
        bad += compare(kind, "IMM", P, Oi, false, 1e-6);
        for (size_t i = 0; i < P.size(); ++i)
            for (int l = 0; l < 32; ++l)
                for (int j = 0; j < 4; ++j) bad += bits_of(Oi[i].d[l][j]) != bits_of(Or[i].d[l][j]);
        n += (int)P.size();
    }
    check(kind, "selectors as immediates == registers", n, bad);
}

// Every scale byte 0x00..0xFF on one block. Asserted where the format defines a value; observed elsewhere.
static void sweep_scales_nvf4() {
    for (int side = 0; side < 2; ++side)
        for (double v : {6.0, 0.5}) {
            if (side == 1 && v == 0.5) continue;
            std::vector<Probe> P;
            for (int b = 0; b < 256; ++b) {
                Logical L = blank_logical();
                for (int k = 0; k < 64; ++k)
                    for (int c = 0; c < 8; ++c) L.B[k][c] = side == 0 ? 2 : (k < 16 && c == 0 ? (uint32_t)e2m1_of(v) : 0);
                for (int r = 0; r < 16; ++r)
                    for (int k = 0; k < 64; ++k) L.A[r][k] = side == 1 ? 2 : (k < 16 && r == 0 ? (uint32_t)e2m1_of(v) : 0);
                Probe p = blank(NVF4);
                pack(NVF4, L, p);
                if (side == 0) setf(p.sfa[0], 0, 8, (uint32_t)b);
                else setf(p.sfb[0], 0, 8, (uint32_t)b);
                P.push_back(p);
            }
            const std::vector<Out> O = run(NVF4, P);
            int bad = 0, topIgnored = 0, topOther = 0;
            std::string nan7f, top80;
            for (int b = 0; b < 256; ++b) {
                const double got = gpu_at(O[b], 0, 0) / (16 * v), want = e4m3v(b & 0x7F);
                if (b < 0x7F) {
                    if (got != want) {
                        if (bad < 4) std::printf("  scale byte 0x%02X: factor %.9g, E4M3 says %.9g\n", b, got, want);
                        ++bad;
                    }
                } else if (b == 0x7F || b == 0xFF) {
                    char t[64];
                    std::snprintf(t, sizeof t, "0x%02X -> %g; ", b, got);
                    nan7f += t;
                } else {
                    if (got == want) ++topIgnored;
                    else {
                        ++topOther;
                        if (topOther <= 3) {
                            char t[64];
                            std::snprintf(t, sizeof t, "0x%02X -> %g; ", b, got);
                            top80 += t;
                        }
                    }
                }
            }
            char name[64];
            std::snprintf(name, sizeof name, "%s scale 0x00..0x7E on codes %g", side ? "B" : "A", v);
            check(NVF4, name, 127, bad);
            char buf[300];
            std::snprintf(buf, sizeof buf, "%s scale %s 0x80..0xFE: %d act as byte & 0x7F, %d otherwise %s (codes %g)",
                          side ? "B" : "A", nan7f.c_str(), topIgnored, topOther, top80.c_str(), v);
            obs(NVF4, buf);
        }
}

static void sweep_mxf8() {
    // UE8M0 scale bytes on A.
    std::vector<Probe> P;
    for (int b = 0; b < 256; ++b) {
        Logical L = blank_logical();
        for (int k = 0; k < 32; ++k) {
            L.A[0][k] = 2 << 2;
            for (int c = 0; c < 8; ++c) L.B[k][c] = 0x38;
        }
        Probe p = blank(MXF8);
        pack(MXF8, L, p);
        setf(p.sfa[0], 0, 8, (uint32_t)b);
        P.push_back(p);
    }
    std::vector<Out> O = run(MXF8, P);
    {
        int bad = 0;
        for (int b = 0; b < 255; ++b) {
            const float want = (float)(32 * ue8m0v(b)), got = gpu_at(O[b], 0, 0);
            if (want != got) {
                if (bad < 4) std::printf("  ue8m0 0x%02X: gpu %g expected %g\n", b, got, want);
                ++bad;
            }
        }
        check(MXF8, "UE8M0 scale 0x00..0xFE = 2^(b-127)", 255, bad);
        char buf[200];
        std::snprintf(buf, sizeof buf, "UE8M0 0xFF -> %g; 0x00 -> %g (2^-127 * 32 = %g)", gpu_at(O[255], 0, 0),
                      gpu_at(O[0], 0, 0), std::ldexp(1.0, -122));
        obs(MXF8, buf);
    }
    // Every E4M3 byte as an activation, times E2M1 1.0.
    P.clear();
    for (int b = 0; b < 256; ++b) {
        Logical L = blank_logical();
        L.A[0][0] = 2 << 2;
        L.B[0][0] = (uint32_t)b;
        Probe p = blank(MXF8);
        pack(MXF8, L, p);
        P.push_back(p);
    }
    O = run(MXF8, P);
    {
        int bad = 0;
        std::string nans;
        for (int b = 0; b < 256; ++b) {
            const double want = e4m3v(b);
            const float got = gpu_at(O[b], 0, 0);
            if (std::isnan(want)) {
                char t[48];
                std::snprintf(t, sizeof t, "0x%02X -> %g; ", b, got);
                nans += t;
            } else if ((float)want != got) {
                if (bad < 4) std::printf("  e4m3 0x%02X: gpu %g expected %g\n", b, got, want);
                ++bad;
            }
        }
        check(MXF8, "every E4M3 byte (subnormals incl.)", 254, bad);
        obs(MXF8, "E4M3 NaN bytes: " + nans);
    }
    // Padding bits of the E2M1 byte: random bits in 7,6,1,0; and codes left in the low nibble unshifted.
    for (int mode = 0; mode < 2; ++mode) {
        P.clear();
        for (int i = 0; i < 200; ++i) {
            Probe p = rand_probe(MXF8);
            for (int l = 0; l < 32; ++l)
                for (int j = 0; j < 4; ++j) {
                    uint32_t w = p.a[l][j];
                    for (int e = 0; e < 4; ++e) {
                        uint32_t c = getf(w, e, 8);
                        c = mode == 0 ? (c | (rnd(256) & 0xC3)) : (c >> 2);   // mode 1: code in bits 3..0
                        setf(w, e, 8, c);
                    }
                    p.a[l][j] = w;
                }
            P.push_back(p);
        }
        O = run(MXF8, P);
        const int bad = compare(MXF8, "PAD", P, O, false, 1e-6, nullptr, true);
        obs(MXF8, mode == 0 ? "E2M1 byte with random padding bits 7,6,1,0: outputs differing from 'bits 5..2 only': " +
                                  std::to_string(bad) + " of " + std::to_string(P.size() * 128)
                            : "E2M1 code left in bits 3..0: outputs differing from 'bits 5..2 only': " + std::to_string(bad) +
                                  " of " + std::to_string(P.size() * 128));
    }
}

// What the E2M1 operand of mxf8f6f4 makes of every byte 0x00..0xFF (B = 1.0, unit scales).
static void sweep_mxf8_abyte() {
    std::vector<Probe> P;
    for (int b = 0; b < 256; ++b) {
        Logical L = blank_logical();
        L.A[0][0] = (uint32_t)b;
        L.B[0][0] = 0x38;
        Probe p = blank(MXF8);
        pack(MXF8, L, p);
        P.push_back(p);
    }
    const std::vector<Out> O = run(MXF8, P);
    int asCentral = 0;
    for (int b = 0; b < 256; ++b) asCentral += (double)gpu_at(O[b], 0, 0) == e2m1v((b >> 2) & 15);
    obs(MXF8, "E2M1 operand byte 0x00..0xFF read as code (b>>2)&15: " + std::to_string(asCentral) + " of 256; values by byte:");
    for (int row = 0; row < 16; ++row) {
        std::string s = "  ";
        for (int c = 0; c < 16; ++c) {
            char t[24];
            std::snprintf(t, sizeof t, " %02X:%g", row * 16 + c, gpu_at(O[row * 16 + c], 0, 0));
            s += t;
        }
        obs(MXF8, s);
    }
}

// All 16 x 16 E2M1 products, one at a time.
static void check_e2m1_pairs() {
    std::vector<Probe> P;
    for (int a = 0; a < 16; ++a)
        for (int b = 0; b < 16; ++b) {
            Logical L = blank_logical();
            L.A[0][0] = (uint32_t)a, L.B[0][0] = (uint32_t)b;
            Probe p = blank(NVF4);
            pack(NVF4, L, p);
            P.push_back(p);
        }
    check(NVF4, "all 256 E2M1 x E2M1 products", 256, compare(NVF4, "E2", P, run(NVF4, P), true));
    P.clear();
    for (int a = 0; a < 16; ++a)
        for (int b = 0; b < 16; ++b) {
            Logical L = blank_logical();
            L.A[0][0] = (uint32_t)a << 2, L.B[0][0] = (uint32_t)e4m3_of(e2m1v(b));
            Probe p = blank(MXF8);
            pack(MXF8, L, p);
            P.push_back(p);
        }
    check(MXF8, "all 16 E2M1 codes x E4M3", 256, compare(MXF8, "E2", P, run(MXF8, P), true));
}

// ---- rounding and accumulation (observations) ----
// Sets A[0][k] * B[k][0] = 2^e (with per-chunk scales for NVF4 when needed). false if the format cannot.
static bool set_pow2(int kind, Probe& p, Logical& L, int k, int e, double sign) {
    switch (kind) {
    case F16: {
        const int ea = (e + (e > 0)) / 2, eb = e - ea;
        if (ea < -14 || ea > 15 || eb < -14 || eb > 15) return false;
        L.A[0][k] = f16_of(sign * std::ldexp(1, ea)), L.B[k][0] = f16_of(std::ldexp(1, eb));
        return true;
    }
    case BF16: {
        const int ea = (e + (e > 0)) / 2, eb = e - ea;
        if (ea < -126 || ea > 127 || eb < -126 || eb > 127) return false;
        L.A[0][k] = bf16_of(sign * std::ldexp(1, ea)), L.B[k][0] = bf16_of(std::ldexp(1, eb));
        return true;
    }
    case NVF4: {   // element powers -1..2 on each side, scale powers -6..8 on each side (normal UE4M3 only)
        for (int xa = 2; xa >= -1; --xa)
            for (int xb = 2; xb >= -1; --xb) {
                const int rest = e - xa - xb, sa = (rest + (rest > 0)) / 2, sb = rest - sa;
                if (sa < -6 || sa > 8 || sb < -6 || sb > 8) continue;
                L.A[0][k] = (uint32_t)e2m1_of(sign * std::ldexp(1, xa)), L.B[k][0] = (uint32_t)e2m1_of(std::ldexp(1, xb));
                setf(p.sfa[0], k / 16, 8, (uint32_t)((sa + 7) << 3));
                setf(p.sfb[0], k / 16, 8, (uint32_t)((sb + 7) << 3));
                return true;
            }
        return false;
    }
    default: {   // E2M1 power -1..2 times E4M3 power -9..8, unit scales
        for (int xa = 2; xa >= -1; --xa) {
            const int xb = e - xa;
            if (xb < -9 || xb > 8) continue;
            L.A[0][k] = (uint32_t)e2m1_of(sign * std::ldexp(1, xa)) << 2, L.B[k][0] = (uint32_t)e4m3_of(std::ldexp(1, xb));
            return true;
        }
        return false;
    }
    }
}
static void precision_probes(int kind) {
    const int K = geo(kind).K;
    char buf[400];
    // R1: C = 2^23 (ulp 1) plus one product.
    {
        const double ps[][2] = {{1.5, 0.5}, {1, 0.5}, {0.5, 0.5}, {-0.5, 0.5}, {-1, 0.5}, {-1.5, 0.5}, {1.5, 1}};
        std::vector<Probe> P;
        for (auto& pr : ps) {
            Logical L = blank_logical();
            L.A[0][0] = codeA(kind, pr[0]), L.B[0][0] = codeB(kind, pr[1]), L.C[0][0] = 8388608.0f;
            Probe p = blank(kind);
            pack(kind, L, p);
            P.push_back(p);
        }
        const std::vector<Out> O = run(kind, P);
        std::string s = "C=2^23 plus one product p -> D-2^23:";
        for (size_t i = 0; i < P.size(); ++i) {
            char t[48];
            std::snprintf(t, sizeof t, " p=%g:%g", ps[i][0] * ps[i][1], gpu_at(O[i], 0, 0) - 8388608.0);
            s += t;
        }
        obs(kind, s + "  (RN-even: 1 0 0 0 -0.5 -1 2; truncation: 0 0 0 -0.5 -0.5 -1 1)");
    }
    // R2: C = 2^23 plus K products of 0.25 each; and the same with C = 0.
    {
        std::vector<Probe> P;
        for (float c : {8388608.0f, 0.0f}) {
            Logical L = blank_logical();
            for (int k = 0; k < K; ++k) L.A[0][k] = codeA(kind, 0.5), L.B[k][0] = codeB(kind, 0.5);
            L.C[0][0] = c;
            Probe p = blank(kind);
            pack(kind, L, p);
            P.push_back(p);
        }
        const std::vector<Out> O = run(kind, P);
        std::snprintf(buf, sizeof buf,
                      "C=2^23 plus %d products of 0.25 -> D-2^23 = %g (exact %g; one rounding of the whole sum %g; "
                      "rounding after every product 0); C=0 -> %g",
                      K, gpu_at(O[0], 0, 0) - 8388608.0, K / 4.0, std::nearbyint(K / 4.0), gpu_at(O[1], 0, 0));
        obs(kind, buf);
    }
    // R3: +2^gap, -2^gap and +1 in one instruction (C = 0): does the small term survive the big ones?
    // R4: 2^gap + 1 (no cancellation): result - 2^gap.
    {
        std::vector<Probe> P3, P4;
        std::vector<int> gaps;
        for (int gap = 0; gap <= 40; ++gap) {
            bool ok = false;
            for (int lo = 0; lo >= -30 && !ok; --lo) {
                Probe p = blank(kind), q;
                Logical L = blank_logical();
                // the small product goes to the last block (its own scales for NVF4)
                if (!set_pow2(kind, p, L, 0, lo + gap, 1) || !set_pow2(kind, p, L, K - 1, lo, 1)) continue;
                q = p;
                Logical M = L;
                if (!set_pow2(kind, p, L, 1, lo + gap, -1)) continue;
                pack(kind, L, p);
                pack(kind, M, q);
                p.pad[0] = q.pad[0] = (uint16_t)(-lo);   // remembered for printing
                P3.push_back(p);
                P4.push_back(q);
                ok = true;
            }
            if (ok) gaps.push_back(gap);
        }
        const std::vector<Out> O3 = run(kind, P3), O4 = run(kind, P4);
        std::string s3 = "+2^(lo+gap) -2^(lo+gap) +2^lo, C=0: D/2^lo by gap:", s4 = "2^(lo+gap) + 2^lo: (D-2^(lo+gap))/2^lo by gap:";
        for (size_t i = 0; i < gaps.size(); ++i) {
            const int lo = -(int)P3[i].pad[0];
            char t[40];
            std::snprintf(t, sizeof t, " %d:%g", gaps[i], gpu_at(O3[i], 0, 0) / std::ldexp(1, lo));
            s3 += t;
            std::snprintf(t, sizeof t, " %d:%g", gaps[i],
                          ((double)gpu_at(O4[i], 0, 0) - std::ldexp(1, lo + gaps[i])) / std::ldexp(1, lo));
            s4 += t;
        }
        obs(kind, s3);
        obs(kind, s4);
    }
    // R5: single products with full mantissas (C = 0): exact?
    if (kind == F16 || kind == BF16) {
        std::vector<Probe> P;
        for (int i = 0; i < 500; ++i) {
            Logical L = blank_logical();
            L.A[0][0] = rand_codeA(kind), L.B[0][0] = rand_codeB(kind);
            Probe p = blank(kind);
            pack(kind, L, p);
            P.push_back(p);
        }
        const std::vector<Out> O = run(kind, P);
        int exact = 0;
        for (size_t i = 0; i < P.size(); ++i) {
            Logical L;
            unpack(kind, P[i], L);
            exact += (double)gpu_at(O[i], 0, 0) == elA(kind, L.A[0][0]) * elB(kind, L.B[0][0]);
        }
        std::snprintf(buf, sizeof buf, "single products with full mantissas exact: %d of %zu", exact, P.size());
        obs(kind, buf);
    }
    // R6: subnormal, infinite and NaN inputs; subnormal C and results.
    if (kind == F16 || kind == BF16) {
        struct T {
            const char* what;
            double a, b;
            float c;
        };
        std::vector<T> ts;
        if (kind == F16)
            ts = {{"subnormal 2^-20 x 2^10", std::ldexp(1, -20), std::ldexp(1, 10), 0},
                  {"2^-14 x 2^-14 (= 2^-28)", std::ldexp(1, -14), std::ldexp(1, -14), 0},
                  {"inf x 1", INFINITY, 1, 0},
                  {"inf x 0", INFINITY, 0, 0},
                  {"0 x 0, C = 2^-140 (FP32 subnormal)", 0, 0, (float)std::ldexp(1, -140)}};
        else
            ts = {{"subnormal 2^-130 x 2^10", std::ldexp(1, -130), std::ldexp(1, 10), 0},
                  {"2^-70 x 2^-70 (= 2^-140, FP32 subnormal)", std::ldexp(1, -70), std::ldexp(1, -70), 0},
                  {"inf x 1", INFINITY, 1, 0},
                  {"inf x 0", INFINITY, 0, 0},
                  {"0 x 0, C = 2^-140 (FP32 subnormal)", 0, 0, (float)std::ldexp(1, -140)}};
        std::vector<Probe> P;
        for (const T& t : ts) {
            Logical L = blank_logical();
            L.A[0][0] = codeA(kind, t.a), L.B[0][0] = codeB(kind, t.b), L.C[0][0] = t.c;
            Probe p = blank(kind);
            pack(kind, L, p);
            P.push_back(p);
        }
        const std::vector<Out> O = run(kind, P);
        std::string s = "special inputs:";
        for (size_t i = 0; i < ts.size(); ++i) {
            char t[120];
            std::snprintf(t, sizeof t, " [%s -> %g]", ts[i].what, gpu_at(O[i], 0, 0));
            s += t;
        }
        obs(kind, s);
    }
}

static void check_ldmatrix() {
    std::vector<uint8_t> ta(16 * 32), tb(8 * 32);
    for (auto& x : ta) x = (uint8_t)rnd(256);
    for (auto& x : tb) x = (uint8_t)rnd(256);
    uint8_t *dta, *dtb;
    uint32_t *doa, *dob;
    CK(cudaMalloc(&dta, 512));
    CK(cudaMalloc(&dtb, 256));
    CK(cudaMalloc(&doa, 512));
    CK(cudaMalloc(&dob, 256));
    CK(cudaMemcpy(dta, ta.data(), 512, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dtb, tb.data(), 256, cudaMemcpyHostToDevice));
    ldm_kernel<<<1, 32>>>(dta, dtb, doa, dob);
    CK(cudaDeviceSynchronize());
    std::vector<uint32_t> oa(128), ob(64);
    CK(cudaMemcpy(oa.data(), doa, 512, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ob.data(), dob, 256, cudaMemcpyDeviceToHost));
    int bad = 0;
    for (int l = 0; l < 32; ++l) {
        const int g = l >> 2, t = l & 3;
        for (int r = 0; r < 4; ++r) {
            uint32_t w;
            std::memcpy(&w, &ta[(g + 8 * (r & 1)) * 32 + 16 * (r >> 1) + 4 * t], 4);
            bad += w != oa[l * 4 + r];
        }
        for (int r = 0; r < 2; ++r) {
            uint32_t w;
            std::memcpy(&w, &tb[g * 32 + 16 * r + 4 * t], 4);
            bad += w != ob[l * 2 + r];
        }
    }
    CK(cudaFree(dta));
    CK(cudaFree(dtb));
    CK(cudaFree(doa));
    CK(cudaFree(dob));
    std::printf("CHECK %-28s %-40s %6d probes  %s (%d mismatching words)\n", "ldmatrix m8n8 x4 / x2",
                "smem tile -> A / B fragment (byte view)", 1, bad ? "FAIL" : "ok", bad);
    if (bad) g_fail = 1;
}

// ---- the checkpoint's bytes through mxf4nvf4, as stored and in fragment order ----
static bool read_file_at(const char* path, unsigned long long off, void* dst, size_t n) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    bool ok = _fseeki64(f, (long long)off, SEEK_SET) == 0 && std::fread(dst, 1, n, f) == n;
    std::fclose(f);
    return ok;
}
static void check_gemv(const char* what, int R, int K, const std::vector<uint8_t>& W, const std::vector<uint8_t>& SW) {
    const int KB = K / 2, KS = K / 16, steps = K / 64;
    std::vector<uint8_t> X(8 * KB), SX(8 * KS), Wf(W.size());
    for (auto& x : X) x = (uint8_t)rnd(256);
    for (auto& x : SX) x = (uint8_t)(0x28 + rnd(0x20));   // activation-like scales 2^-2 .. 2^2
    // fragment order: tile (16 rows, step s) -> 512 bytes, lane l's 16 bytes = its four A registers
    for (int rt = 0; rt < R / 16; ++rt)
        for (int s = 0; s < steps; ++s)
            for (int l = 0; l < 32; ++l)
                for (int r = 0; r < 4; ++r) {
                    const int row = rt * 16 + (l >> 2) + 8 * (r & 1), byte = 32 * s + 16 * (r >> 1) + 4 * (l & 3);
                    std::memcpy(&Wf[((size_t)(rt * steps + s) * 32 + l) * 16 + 4 * r], &W[(size_t)row * KB + byte], 4);
                }
    // CPU: exact sum in double of code x scale x code x scale
    std::vector<double> ref(R * 8), sab(R * 8);
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < 8; ++c) {
            double s = 0, a = 0;
            for (int k = 0; k < K; ++k) {
                const double w = e2m1v(W[(size_t)r * KB + k / 2] >> (4 * (k & 1))) * e4m3v(SW[(size_t)r * KS + k / 16]);
                const double x = e2m1v(X[c * KB + k / 2] >> (4 * (k & 1))) * e4m3v(SX[c * KS + k / 16]);
                s += w * x;
                a += std::fabs(w * x);
            }
            ref[r * 8 + c] = s, sab[r * 8 + c] = a;
        }
    uint8_t *dW, *dWf, *dSW, *dX, *dSX;
    float* dY;
    CK(cudaMalloc(&dW, W.size()));
    CK(cudaMalloc(&dWf, W.size()));
    CK(cudaMalloc(&dSW, SW.size()));
    CK(cudaMalloc(&dX, X.size()));
    CK(cudaMalloc(&dSX, SX.size()));
    CK(cudaMalloc(&dY, sizeof(float) * R * 8 * 2));
    CK(cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dWf, Wf.data(), W.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dSW, SW.data(), SW.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dX, X.data(), X.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dSX, SX.data(), SX.size(), cudaMemcpyHostToDevice));
    const int threads = 128, blocks = (R / 16 * 32 + threads - 1) / threads;
    gemv_nvf4<false><<<blocks, threads>>>(dW, dSW, dX, dSX, dY, R, K);
    gemv_nvf4<true><<<blocks, threads>>>(dWf, dSW, dX, dSX, dY + R * 8, R, K);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<float> Y(R * 16);
    CK(cudaMemcpy(Y.data(), dY, sizeof(float) * R * 16, cudaMemcpyDeviceToHost));
    int bad = 0, diff = 0;
    double maxrel = 0;
    for (int i = 0; i < R * 8; ++i) {
        const double err = std::fabs(Y[i] - ref[i]) / sab[i];
        maxrel = std::max(maxrel, err);
        if (!(err <= 1e-6)) {
            if (bad < 4) std::printf("  %s: output %d gpu %.9g cpu %.9g\n", what, i, Y[i], ref[i]);
            ++bad;
        }
        diff += bits_of(Y[i]) != bits_of(Y[R * 8 + i]);
    }
    for (void* p : {(void*)dW, (void*)dWf, (void*)dSW, (void*)dX, (void*)dSX, (void*)dY}) CK(cudaFree(p));
    std::printf("CHECK %-28s %-40s %6d outputs %s (%d off by > 1e-6 sum|p|; max %.3g; stored vs fragment order: %d "
                "differ)\n",
                "mxf4nvf4 GEMV", what, R * 8, bad || diff ? "FAIL" : "ok", bad, maxrel, diff);
    if (bad || diff) g_fail = 1;
}

int main() {
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("mma_probe: %s, compute capability %d.%d, %d SMs\n", prop.name, prop.major, prop.minor,
                prop.multiProcessorCount);
    for (int kind : {F16, BF16, NVF4, MXF8, F8F6F4}) {
        check_layouts(kind);
        check_exact_random(kind);
        check_random(kind);
    }
    check_scale_maps(NVF4);
    check_scale_maps(MXF8);
    check_imm(NVF4);
    check_imm(MXF8);
    check_e2m1_pairs();
    sweep_scales_nvf4();
    sweep_mxf8();
    sweep_mxf8_abyte();
    for (int kind : {F16, BF16, NVF4, MXF8}) precision_probes(kind);
    check_ldmatrix();
    {
        // synthetic: 64 rows x 1024 values, all codes and all valid scale bytes (subnormals included)
        const int R = 64, K = 1024;
        std::vector<uint8_t> W(R * K / 2), SW(R * K / 16);
        for (auto& x : W) x = (uint8_t)rnd(256);
        for (auto& x : SW) x = (uint8_t)(1 + rnd(126));
        check_gemv("random 64 x 1024", R, K, W, SW);
    }
    {
        // the checkpoint: layer 9 expert 215 gate_proj, 512 x 2048, 188 subnormal scale bytes
        const char* file = "<models>/RadixArk-Qwen4-35B-A3B-NVFP4/model-00007-of-00011.safetensors";
        std::vector<uint8_t> W(512 * 1024), SW(512 * 128);
        if (read_file_at(file, 4805999128ull, W.data(), W.size()) && read_file_at(file, 1250212376ull, SW.data(), SW.size())) {
            int sub = 0;
            for (uint8_t b : SW) sub += b < 8;
            std::printf("checkpoint L9 E215 gate_proj: %d subnormal scale bytes\n", sub);
            check_gemv("checkpoint L9 E215 gate 512 x 2048", 512, 2048, W, SW);
        } else {
            std::printf("SKIP  checkpoint matrix not readable (%s)\n", file);
        }
    }
    std::printf("%s\n", g_fail ? "mma_probe: FAIL" : "mma_probe: all checks passed");
    return g_fail;
}
