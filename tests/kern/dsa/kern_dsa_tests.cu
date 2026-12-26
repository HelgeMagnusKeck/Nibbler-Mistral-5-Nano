// kern_dsa_tests: the DSA kernels (src/kern/dsa) against an FP64 CPU reference written from docs/nano/03-attention.md:
// cache formats, index scores, the exact top-2048 with ties and its fallback passes, attention over the selection and
// dense up to 2,048 tokens, decode == prompt bit for bit, FP8 KV, long prompt rows (selection without stored scores, up
// to 400,000 positions; a tie at score 0 far wider than a candidate list; rows with heavily overlapping selections),
// the FP8 mma with swapped operands, append without queries (L.iq null: the caches only; the long fills use it), the
// W8A8 group codes (q8) and the A4 rows (a4) of the output against kern/prod's quantizers, the 8-bit prompt attention
// (att8) against an FP64 model of its rule, then decode timings at 32K and 128K context and prompt timings.
//   kern_dsa_tests [check] [speed] [pspeed [T=n] [C=ctx] [Q=noise] [Z=1] [X=cap] [P=rows] [K=8|16] [A=1]] [prof]   (none
//   named: check + speed; pspeed Q: correlated selections, one indexer query for all rows + noise x a per-row one; Z=1:
//   every row's top 2048 a tie at score 0; X: the launches' ctx_cap, P: rows per launch (the engine's form: its whole
//   context as ctx_cap, a chunk in pieces), K: one KV format, A=1: the 8-bit attention (att8, fp8 KV), R=T,C,X,P[,S[,A]]
//   (repeatable): several such runs in one process, S=1 on carve_prompt's scratch (the engine's prompt scratch since
//   lever 26); prof: decodes at 128K for
//   Nsight Compute).
//   Exit 0 only if every check passed.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <vector>

#include "src/kern/dsa/dsa.h"
#include "src/kern/prod/k8.h"
#include "src/kern/prod/prod.h"

using namespace fp4::dsa;

#define CK(x)                                                                                                    \
    do {                                                                                                         \
        cudaError_t e_ = (x);                                                                                    \
        if (e_ != cudaSuccess) {                                                                                 \
            std::printf("FAIL %s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));                \
            std::exit(1);                                                                                        \
        }                                                                                                        \
    } while (0)

namespace {

int g_fail = 0, g_checks = 0;

void check(bool ok, const char* fmt, ...) {
    ++g_checks;
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", buf);
    if (!ok) ++g_fail;
}

// ---- host numerics ----
uint16_t f2bf(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
float bf2f(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}
float rbf(float x) { return bf2f(f2bf(x)); }
float e4m3_val(uint8_t c) {   // OCP E4M3 (fn)
    const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
    const float v = e == 0 ? std::ldexp((float)m, -9) : std::ldexp(1.0f + m / 8.0f, e - 7);
    return s ? -v : v;
}
uint8_t e4m3_enc(float x) {   // RN ties to even, saturating at 448 (the reference's clamp + cast)
    const float ax = std::min(std::fabs(x), 448.0f);
    uint8_t best = 0;
    float bd = INFINITY;
    for (int c = 0; c < 127; ++c) {   // 0..126: every finite non-negative code, ascending
        const float d = std::fabs(e4m3_val((uint8_t)c) - ax);
        if (d < bd || (d == bd && (c & 1) == 0)) bd = d, best = (uint8_t)c;
    }
    return (uint8_t)(best | (std::signbit(x) && best ? 0x80 : 0));
}
float pow2_scale(float amax) {   // 2^ceil(log2(amax / 448)) from the f32 quotient
    const float r = amax / 448.0f;
    uint32_t u;
    std::memcpy(&u, &r, 4);
    if ((u & 0x7FFFFFu) == 0) return r;
    u = ((u >> 23) + 1u) << 23;
    float s;
    std::memcpy(&s, &u, 4);
    return s;
}

// ---- inputs: hash-generated on the device, downloaded for the rows a check needs ----
constexpr int kOffQ = 0, kOffK = 4096, kOffV = 4352, kOffIk = 4608, kOffIq = 4736, kOffIw = 5248, kIn = 5252;
constexpr int kLdIn = 5256;

struct GenRow {
    uint32_t seed;
    int32_t pos;
    int32_t ikmode;   // 0 random, 1 period (pos % ikparam), 2 one key for all, 3 one key + 2 % noise
    int32_t ikparam;
    float qnoise = -1.0f;   // < 0: indexer query and weights per row; else one shared + qnoise x per-row noise
    int32_t qmode = 0;      // 1: the four indexer heads share one query, head weights negative (scores <= 0, half of
                            // them exactly 0: the top 2048 are a tie at 0)
};

__device__ uint32_t mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}
__device__ float unorm(uint32_t a, uint32_t b, uint32_t c) {   // about N(0, 1) (sum of four uniforms)
    const uint32_t h = mix32(a * 0x9E3779B1u ^ mix32(b * 0x85EBCA77u ^ mix32(c + 0x632BE5ABu)));
    const uint32_t h2 = mix32(h ^ 0x27D4EB2Fu);
    const float s = (float)(h & 0xFFFFu) + (float)(h >> 16) + (float)(h2 & 0xFFFFu) + (float)(h2 >> 16);
    return (s * (1.0f / 65536.0f) - 2.0f) * 1.7320508f;
}

__global__ void gen_kernel(const GenRow* rows, float* f, uint16_t* h) {
    const int r = blockIdx.x;
    const GenRow g = rows[r];
    for (int c = threadIdx.x; c < kIn; c += blockDim.x) {
        float x;
        if (c < kOffK) {
            x = 2.0f * unorm(g.seed, g.pos, c);
        } else if (c < kOffV) {
            x = unorm(g.seed + 1, g.pos, c);
        } else if (c < kOffIk) {
            x = unorm(g.seed + 2, g.pos, c);
        } else if (c < kOffIq) {
            const int p = g.ikmode == 1 ? g.pos % g.ikparam : g.ikmode >= 2 ? 0 : g.pos;
            x = unorm(g.seed + 3, p, c) * 2.0f + 0.5f;
            if (g.ikmode == 3) x = x + 0.02f * unorm(g.seed + 4, g.pos, c);
        } else if (c < kOffIw) {
            const int cq = g.qmode == 1 ? kOffIq + ((c - kOffIq) & 127) : c;
            x = g.qnoise < 0.0f ? unorm(g.seed + 5, g.pos, cq)
                                : unorm(g.seed + 5, 0, cq) + g.qnoise * unorm(g.seed + 7, g.pos, cq);
        } else {
            x = g.qnoise < 0.0f ? unorm(g.seed + 6, g.pos, c)
                                : unorm(g.seed + 6, 0, c) + g.qnoise * unorm(g.seed + 8, g.pos, c);
            if (g.qmode == 1) x = -fabsf(x) - 0.1f;
        }
        f[(size_t)r * kLdIn + c] = x;
        h[(size_t)r * kLdIn + c] = __bfloat16_as_ushort(__float2bfloat16_rn(x));
    }
}

__global__ void flush_kernel(float* p, size_t n, float v) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        p[i] = p[i] * 0.5f + v;
}
// Read bandwidth reference for the timings (the laptop's clocks vary with its power mode).
__global__ void read_kernel(const float4* p, size_t n, float* out) {
    float a = 0.0f;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const float4 v = __ldcg(p + i);   // normal eviction priority: it must push other lines out of L2
        a += (v.x + v.y) + (v.z + v.w);
    }
    if (a == -1.0f) *out = a;
}

// The decode score kernel holds the keys as the mma's A operand, the prompt kernel the queries; their scores agree
// bit for bit only if an mma entry is the same whichever operand holds which of the two vectors (same products, same
// k order). Per warp one tile: Y (16 rows) x X (8 rows) as D = Y X^T, and X as A against Y's two halves as B
// (E = X Y^T), four k-steps of 32 codes each, as the kernels chain them.
__device__ __forceinline__ void mma_e4m3_t(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                           uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__global__ void mma_swap_kernel(const uint32_t* X, const uint32_t* Y, int tiles, float* D, float* E) {
    const int w = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5), lane = threadIdx.x & 31, g = lane >> 2,
              t = lane & 3;
    if (w >= tiles) return;
    const uint32_t* x = X + (size_t)w * 8 * 32;    // 8 rows x 128 codes
    const uint32_t* y = Y + (size_t)w * 16 * 32;   // 16 rows x 128 codes
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f}, e0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, e1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < 4; ++s) {
        const int u = 8 * s + t, v = u + 4;
        mma_e4m3_t(d, y[g * 32 + u], y[(g + 8) * 32 + u], y[g * 32 + v], y[(g + 8) * 32 + v], x[g * 32 + u], x[g * 32 + v]);
        mma_e4m3_t(e0, x[g * 32 + u], x[g * 32 + u], x[g * 32 + v], x[g * 32 + v], y[g * 32 + u], y[g * 32 + v]);
        mma_e4m3_t(e1, x[g * 32 + u], x[g * 32 + u], x[g * 32 + v], x[g * 32 + v], y[(g + 8) * 32 + u],
                   y[(g + 8) * 32 + v]);
    }
    float* dt = D + (size_t)w * 128;   // [16 y][8 x]
    float* et = E + (size_t)w * 128;   // [8 x][16 y]
    dt[g * 8 + 2 * t] = d[0], dt[g * 8 + 2 * t + 1] = d[1], dt[(g + 8) * 8 + 2 * t] = d[2],
    dt[(g + 8) * 8 + 2 * t + 1] = d[3];
    et[g * 16 + 2 * t] = e0[0], et[g * 16 + 2 * t + 1] = e0[1];
    et[g * 16 + 8 + 2 * t] = e1[0], et[g * 16 + 8 + 2 * t + 1] = e1[1];
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}
template <typename T>
std::vector<T> down(const T* d, size_t n) {
    std::vector<T> v(n);
    CK(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

// ---- the test rig ----
constexpr int kMaxRows = 8192;      // gen / append rows per launch (the longest timed prompt chunk)
constexpr int kPromptRows = 1024;   // prompt chunk
constexpr int kSlots = 409600;      // cache slots; the longest context of a check
constexpr int kPromptCtx = kSlots;
constexpr int kDecRows = 8;
constexpr int kDecCtx = 131072;     // timings

struct Seq {
    const char* name;
    uint32_t seed;
    int base;
    int ikmode, ikparam;
    float qnoise = -1.0f;   // GenRow::qnoise
    int qmode = 0;          // GenRow::qmode
};

struct Dev {
    int slots = 0;
    uint8_t *kv16 = nullptr, *kv8 = nullptr, *ikc = nullptr;
    float* iks = nullptr;
    uint16_t *knw = nullptr, *knb = nullptr;
    float* inf = nullptr;
    uint16_t* inh = nullptr;
    float* out = nullptr;
    uint16_t* out16 = nullptr;
    void *scp = nullptr, *scd = nullptr;
    Scratch sp, sd;          // prompt / decode scratch
    GenRow* gen = nullptr;   // mapped
    Row* rows = nullptr;     // mapped
    GenRow* gen_d = nullptr;
    Row* rows_d = nullptr;
    std::vector<uint16_t> knw_h, knb_h;
    cudaStream_t s = nullptr;
};

struct RowRec {
    const Seq* seq = nullptr;
    int pos = 0;
    std::vector<float> in, out, scores, iw;
    std::vector<int32_t> sel;
    std::vector<float> dout;    // prompt rows: a decode of the same row (its scores are the reference scores)
    std::vector<int32_t> dsel;
    std::vector<uint8_t> iq;
};

Layer make_layer(Dev& D, KvFmt kvf, Fmt in, const Scratch& sc) {
    Layer L;
    L.in = in;
    const void* base = in == Fmt::f32 ? (const void*)D.inf : (const void*)D.inh;
    const size_t es = in == Fmt::f32 ? 4 : 2;
    auto at = [&](int off) { return (const void*)((const uint8_t*)base + off * es); };
    L.q = at(kOffQ), L.k = at(kOffK), L.v = at(kOffV), L.ik = at(kOffIk), L.iq = at(kOffIq), L.iw = at(kOffIw);
    L.ld_q = L.ld_k = L.ld_v = L.ld_ik = L.ld_iq = L.ld_iw = kLdIn;
    L.k_norm_w = D.knw, L.k_norm_b = D.knb;
    L.kv_fmt = kvf;
    L.kv = kvf == KvFmt::bf16 ? D.kv16 : D.kv8;
    L.ikc = D.ikc, L.iks = D.iks;
    L.out = D.out, L.ld_out = kQ;
    L.sc = sc;
    return L;
}

void gen(Dev& D, const std::vector<GenRow>& g) {
    CK(cudaStreamSynchronize(D.s));
    std::memcpy(D.gen, g.data(), g.size() * sizeof(GenRow));
    gen_kernel<<<(unsigned)g.size(), 256, 0, D.s>>>(D.gen_d, D.inf, D.inh);
    CK(cudaGetLastError());
}

GenRow gen_row(const Seq& q, int pos) { return GenRow{q.seed, pos, q.ikmode, q.ikparam, q.qnoise, q.qmode}; }

// One launch over rows (seq, pos) (prompt: one sequence; decode: any; seq null: a skipped row), records for the rows
// whose indices are in `keep`. Prompt launches keep no scores: the records of rows with pos >= 2048 get them from a
// decode of the same rows afterwards (each score is one mma column: the same bits in either form), with that decode's
// selection and output for a bit comparison.
enum class Kind { prompt, decode, append };
struct RunOpt {
    KvFmt kvf = KvFmt::bf16;
    Fmt in = Fmt::f32;
    bool out16 = false;
    const Scratch* scp = nullptr;   // prompt launches on this scratch instead of D.sp (carve_prompt's)
    bool no_query = false;   // L.iq null: append writes the caches only (dsa.h), any number of rows
};
std::vector<RowRec> run(Dev& D, Kind kind, const std::vector<std::pair<const Seq*, int>>& rr, const std::vector<int>& keep,
                        const RunOpt& o = {});
void decode_scores(Dev& D, std::vector<RowRec>& recs, const RunOpt& o) {
    std::vector<RowRec*> todo;
    for (auto& r : recs)
        if (r.pos >= kTopK) todo.push_back(&r);
    for (size_t a = 0; a < todo.size(); a += kDecRows) {
        std::vector<std::pair<const Seq*, int>> rr;
        std::vector<int> keep;
        for (size_t i = a; i < std::min(todo.size(), a + kDecRows); ++i) {
            keep.push_back((int)rr.size());
            rr.push_back({todo[i]->seq, todo[i]->pos});
        }
        auto dec = run(D, Kind::decode, rr, keep, o);
        for (size_t i = 0; i < dec.size(); ++i) {
            RowRec& R = *todo[a + i];
            R.scores = std::move(dec[i].scores);
            R.dsel = std::move(dec[i].sel);
            R.dout = std::move(dec[i].out);
        }
    }
}
std::vector<RowRec> run(Dev& D, Kind kind, const std::vector<std::pair<const Seq*, int>>& rr, const std::vector<int>& keep,
                        const RunOpt& o) {
    const int n = (int)rr.size();
    std::vector<GenRow> g(n);
    int ctx = 1;
    for (int i = 0; i < n; ++i) {
        g[i] = rr[i].first ? gen_row(*rr[i].first, std::max(rr[i].second, 0)) : GenRow{1, 0, 0, 1};
        ctx = std::max(ctx, rr[i].second + 1);
    }
    gen(D, g);
    CK(cudaStreamSynchronize(D.s));
    for (int i = 0; i < n; ++i) D.rows[i] = rr[i].first ? Row{rr[i].first->base, rr[i].second} : Row{0, -1};
    const Scratch& sc = kind == Kind::decode ? D.sd : o.scp ? *o.scp : D.sp;
    Layer L = make_layer(D, o.kvf, o.in, sc);
    if (o.out16) L.out = nullptr, L.out16 = D.out16, L.ld_out16 = kQ;
    if (o.no_query) L.iq = nullptr, L.iw = nullptr;
    if (kind == Kind::append) {
        CK(append(L, D.rows_d, n, D.s));
    } else {
        CK(cudaMemsetAsync(D.out, 0xFF, (size_t)n * kQ * 4, D.s));   // NaN sentinel: skipped rows stay so
        if (kind == Kind::prompt) CK(prompt(L, D.rows_d, n, ctx, D.s));
        else CK(decode(L, D.rows_d, n, ctx, D.s));
    }
    CK(cudaStreamSynchronize(D.s));
    CK(cudaGetLastError());
    std::vector<RowRec> out;
    for (int i : keep) {
        RowRec R;
        R.seq = rr[i].first, R.pos = rr[i].second;
        R.in = down(D.inf + (size_t)i * kLdIn, kIn);
        if (o.out16) {
            const std::vector<uint16_t> h = down(D.out16 + (size_t)i * kQ, kQ);
            R.out.resize(kQ);
            for (int c = 0; c < kQ; ++c) R.out[c] = bf2f(h[c]);
        } else {
            R.out = down(D.out + (size_t)i * kQ, kQ);
        }
        if (R.pos >= kTopK) {
            R.sel = down(sc.sel + (size_t)i * kTopK, kTopK);
            if (kind == Kind::decode) R.scores = down(sc.scores + (size_t)i * sc.ld_scores, (size_t)R.pos + 1);
            R.iq = down(sc.iq + (size_t)i * kIq, kIq);
            R.iw = down(sc.iw + (size_t)i * kIdxHeads, kIdxHeads);
        }
        out.push_back(std::move(R));
    }
    if (kind == Kind::prompt) decode_scores(D, out, o);
    return out;
}

// Prompt of positions [p0, p1) in chunks; records for the positions in `keep_pos`.
std::vector<RowRec> run_prompt(Dev& D, const Seq& q, int p0, int p1, const std::vector<int>& keep_pos, const RunOpt& o = {},
                               int chunk = kPromptRows) {
    std::vector<RowRec> all;
    for (int a = p0; a < p1; a += chunk) {
        const int b = std::min(p1, a + chunk);
        std::vector<std::pair<const Seq*, int>> rr;
        std::vector<int> keep;
        for (int p = a; p < b; ++p) {
            rr.push_back({&q, p});
            if (std::find(keep_pos.begin(), keep_pos.end(), p) != keep_pos.end()) keep.push_back(p - a);
        }
        auto recs = run(D, Kind::prompt, rr, keep, o);
        for (auto& r : recs) all.push_back(std::move(r));
    }
    return all;
}

// append only, without queries: launches of up to kMaxRows rows, more than the prompt scratch's kPromptRows
void fill(Dev& D, const Seq& q, int p0, int p1, const RunOpt& o = {}) {
    RunOpt f = o;
    f.no_query = true;
    for (int a = p0; a < p1; a += kMaxRows) {
        std::vector<std::pair<const Seq*, int>> rr;
        for (int p = a; p < std::min(p1, a + kMaxRows); ++p) rr.push_back({&q, p});
        run(D, Kind::append, rr, {}, f);
    }
}

// ---- host copy of a sequence's caches ----
struct HostCache {
    int base = 0, n = 0;
    KvFmt kvf = KvFmt::bf16;
    std::vector<uint8_t> kv, ikc;
    std::vector<float> iks;
    float K(int p, int i) const {
        if (kvf == KvFmt::bf16) return bf2f(reinterpret_cast<const uint16_t*>(kv.data())[(size_t)p * 512 + i]);
        const uint8_t* r = &kv[(size_t)p * kKvRow8];
        float sc;
        std::memcpy(&sc, r + 512 + 4 * (i >> 7), 4);
        return e4m3_val(r[i]) * sc;
    }
    float V(int p, int i) const {
        if (kvf == KvFmt::bf16) return bf2f(reinterpret_cast<const uint16_t*>(kv.data())[(size_t)p * 512 + 256 + i]);
        const uint8_t* r = &kv[(size_t)p * kKvRow8];
        float sc;
        std::memcpy(&sc, r + 512 + 8 + 4 * (i >> 7), 4);
        return e4m3_val(r[256 + i]) * sc;
    }
};
HostCache fetch(Dev& D, const Seq& q, int n, KvFmt kvf = KvFmt::bf16) {
    HostCache H;
    H.base = q.base, H.n = n, H.kvf = kvf;
    const size_t rb = kv_row_bytes(kvf);
    H.kv = down((kvf == KvFmt::bf16 ? D.kv16 : D.kv8) + (size_t)q.base * rb, (size_t)n * rb);
    H.ikc = down(D.ikc + (size_t)q.base * kIdxRow, (size_t)n * kIdxRow);
    H.iks = down(D.iks + q.base, (size_t)n);
    return H;
}

// ---- reference checks ----
struct Acc {   // worst values over a set of rows
    double att = 0, att_dense = 0, score = 0;
    long long kv_bad = 0, ik_bad = 0, ik_total = 0, iq_bad = 0, iw_bad = 0, sel_rows = 0, sel_exact_bad = 0,
              near_cut = 0, far_swaps = 0, invalid = 0, rows = 0, dec_rows = 0, dec_bad = 0;
};

// Append formats of one row against the host's own rounding of the same inputs (spec 03 4.2, 4.3, 4.6).
void check_append(const Dev& D, const HostCache& H, const RowRec& R, Acc& A) {
    const int p = R.pos;
    if (H.kvf == KvFmt::bf16) {
        const uint16_t* row = reinterpret_cast<const uint16_t*>(H.kv.data()) + (size_t)p * 512;
        for (int i = 0; i < 256; ++i) {
            A.kv_bad += row[i] != f2bf(R.in[kOffK + i]);
            A.kv_bad += row[256 + i] != f2bf(R.in[kOffV + i]);
        }
    } else {
        const uint8_t* row = &H.kv[(size_t)p * kKvRow8];
        for (int b = 0; b < 4; ++b) {
            const int off = (b < 2 ? kOffK : kOffV) + 128 * (b & 1);
            float am = 0;
            for (int i = 0; i < 128; ++i) am = std::max(am, std::fabs(rbf(R.in[off + i])));
            const float s = am > 0 ? pow2_scale(am) : 1.0f;
            float sg;
            std::memcpy(&sg, row + 512 + 4 * b, 4);
            A.kv_bad += sg != s;
            for (int i = 0; i < 128; ++i)
                A.kv_bad += row[(b >> 1) * 256 + (b & 1) * 128 + i] != e4m3_enc(rbf(R.in[off + i]) / s);
        }
    }
    // indexer key: bf16 -> LayerNorm (FP64 here) -> bf16 -> e4m3 per token
    double x[128], mu = 0, var = 0;
    for (int i = 0; i < 128; ++i) x[i] = rbf(R.in[kOffIk + i]), mu += x[i];
    mu /= 128;
    for (int i = 0; i < 128; ++i) var += (x[i] - mu) * (x[i] - mu);
    var /= 128;
    float y[128], am = 0;
    for (int i = 0; i < 128; ++i) {
        y[i] = rbf((float)((x[i] - mu) / std::sqrt(var + 1e-6) * bf2f(D.knw_h[i]) + bf2f(D.knb_h[i])));
        am = std::max(am, std::fabs(y[i]));
    }
    const float s = pow2_scale(std::max(am, 1e-10f));
    A.ik_bad += H.iks[p] != s;
    for (int i = 0; i < 128; ++i) A.ik_bad += H.ikc[(size_t)p * 128 + i] != e4m3_enc(y[i] / s);
    A.ik_total += 129;
    if (p >= kTopK) {
        for (int h = 0; h < 4; ++h) {
            float qa = 0;
            for (int i = 0; i < 128; ++i) qa = std::max(qa, std::fabs(rbf(R.in[kOffIq + h * 128 + i])));
            const float sq = pow2_scale(std::max(qa, 1e-10f));
            for (int i = 0; i < 128; ++i)
                A.iq_bad += R.iq[h * 128 + i] != e4m3_enc(rbf(R.in[kOffIq + h * 128 + i]) / sq);
            A.iw_bad += R.iw[h] != rbf(R.in[kOffIw + h]) * 0.044194173824159216f * sq;
        }
    }
}

// Top-k positions of `sc` (ties to the lower position), ascending.
template <typename T>
std::vector<int32_t> topk(const std::vector<T>& sc) {
    std::vector<int32_t> idx(sc.size());
    for (size_t i = 0; i < sc.size(); ++i) idx[i] = (int32_t)i;
    auto cmp = [&](int32_t a, int32_t b) { return sc[a] > sc[b] || (sc[a] == sc[b] && a < b); };
    const size_t k = std::min(sc.size(), (size_t)kTopK);
    std::nth_element(idx.begin(), idx.begin() + (k - 1), idx.end(), cmp);
    idx.resize(k);
    std::sort(idx.begin(), idx.end());
    return idx;
}

// Scores (FP64 from the cached codes and the GPU's query codes), selection, attention of one row.
void check_row(const HostCache& H, const RowRec& R, Acc& A) {
    const int n = R.pos + 1;
    ++A.rows;
    std::vector<int32_t> list;
    if (n > kTopK) {
        ++A.sel_rows;
        // spec 03 4.4: I = s_k * sum_h w'[h] relu(qc_h . kc)
        double qv[4][128];
        for (int h = 0; h < 4; ++h)
            for (int i = 0; i < 128; ++i) qv[h][i] = e4m3_val(R.iq[h * 128 + i]);
        std::vector<double> ref(n);
        double big = 0;
        for (int s = 0; s < n; ++s) {
            const uint8_t* kc = &H.ikc[(size_t)s * 128];
            double kd[128];
            for (int i = 0; i < 128; ++i) kd[i] = e4m3_val(kc[i]);
            double acc = 0;
            for (int h = 0; h < 4; ++h) {
                double d = 0;
                for (int i = 0; i < 128; ++i) d += qv[h][i] * kd[i];
                acc += (double)R.iw[h] * std::max(d, 0.0);
            }
            ref[s] = acc * H.iks[s];
            big = std::max(big, std::fabs(ref[s]));
        }
        double err = 0;
        for (int s = 0; s < n; ++s) err = std::max(err, std::fabs((double)R.scores[s] - ref[s]));
        A.score = std::max(A.score, err / std::max(big, 1e-30));
        // the GPU's selection: valid, the exact top-k of its own scores, and the top-k of the FP64 scores up to
        // swaps at the cut within the score error
        bool valid = R.sel.size() == (size_t)kTopK;
        for (int i = 0; valid && i < kTopK; ++i)
            valid = R.sel[i] >= 0 && R.sel[i] < n && (i == 0 || R.sel[i] > R.sel[i - 1]);
        A.invalid += !valid;
        A.sel_exact_bad += topk(R.scores) != R.sel;
        const std::vector<int32_t> rt = topk(ref);
        double cut = INFINITY;
        for (int32_t p : rt) cut = std::min(cut, ref[p]);
        std::vector<int32_t> diff;
        std::set_symmetric_difference(rt.begin(), rt.end(), R.sel.begin(), R.sel.end(), std::back_inserter(diff));
        for (int32_t p : diff) {
            if (std::fabs(ref[p] - cut) <= 4 * err + 1e-12) ++A.near_cut;
            else ++A.far_swaps;
        }
        list = R.sel;
        if (!R.dsel.empty()) {
            ++A.dec_rows;
            A.dec_bad += R.dsel != R.sel || R.dout.size() != R.out.size() ||
                         std::memcmp(R.dout.data(), R.out.data(), R.out.size() * 4) != 0;
        }
    } else {
        list.resize(n);
        for (int i = 0; i < n; ++i) list[i] = i;
    }
    // spec 03 4.5 in FP64 over the GPU's list (q rounded to bf16 as the reference)
    double big = 0, err = 0;
    std::vector<double> l(list.size());
    std::vector<double> Vt(list.size());
    for (int h = 0; h < kHeads; ++h) {
        double q[256];
        for (int i = 0; i < 256; ++i) q[i] = rbf(R.in[kOffQ + h * 256 + i]);
        double m = -INFINITY;
        for (size_t j = 0; j < list.size(); ++j) {
            double d = 0;
            for (int i = 0; i < 256; ++i) d += q[i] * H.K(list[j], i);
            l[j] = d * 0.0625;
            m = std::max(m, l[j]);
        }
        double sum = 0;
        for (auto& x : l) x = std::exp(x - m), sum += x;
        for (int i = 0; i < 256; ++i) {
            double o = 0;
            for (size_t j = 0; j < list.size(); ++j) o += l[j] * H.V(list[j], i);
            o /= sum;
            big = std::max(big, std::fabs(o));
            err = std::max(err, std::fabs(o - (double)R.out[h * 256 + i]));
        }
    }
    double& slot = n > kTopK ? A.att : A.att_dense;
    slot = std::max(slot, err / big);
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
}
const RowRec* find(const std::vector<RowRec>& v, int pos) {
    for (auto& r : v)
        if (r.pos == pos) return &r;
    return nullptr;
}
std::vector<uint32_t> stats(const Scratch& sc) { return down(sc.stats, 4); }
void zero_stats(Dev& D) {
    CK(cudaMemset(D.sp.stats, 0, 16));
    CK(cudaMemset(D.sd.stats, 0, 16));
}

void report(const char* what, const Acc& A) {
    check(A.kv_bad == 0, "%s: K/V cache rows exact (%lld values off)", what, A.kv_bad);
    check(A.ik_bad * 200 <= A.ik_total,
          "%s: indexer keys (%lld of %lld codes/scales off: LayerNorm f32 vs f64 at rounding ties)", what, A.ik_bad,
          A.ik_total);
    check(A.iq_bad == 0 && A.iw_bad == 0, "%s: indexer queries and head weights exact (%lld / %lld off)", what,
          A.iq_bad, A.iw_bad);
    if (A.sel_rows) {
        check(A.score < 1e-5, "%s: index scores vs FP64, max error %.2e of the row's largest", what, A.score);
        check(A.invalid == 0 && A.sel_exact_bad == 0,
              "%s: selection = exact top-2048 of the GPU scores, ties to the lower position (%lld of %lld rows off, "
              "%lld invalid)",
              what, A.sel_exact_bad, A.sel_rows, A.invalid);
        check(A.far_swaps == 0, "%s: selection vs FP64 scores: %lld swaps at the cut within the score error, %lld beyond",
              what, A.near_cut, A.far_swaps);
        check(A.att < 2e-5, "%s: sparse attention vs FP64, max error %.2e of the row's largest |o|", what, A.att);
        if (A.dec_rows)
            check(A.dec_bad == 0, "%s: decode of each checked prompt row == the prompt row bit for bit (sel, out; %lld of "
                  "%lld rows off)", what, A.dec_bad, A.dec_rows);
    }
    if (A.rows > A.sel_rows)
        check(A.att_dense < 2e-5, "%s: dense attention (pos < 2048) vs FP64, max error %.2e", what, A.att_dense);
}

// Layer::att8 (attend8_kernel) for the launch of rows p0 .. p1 - 1 of a sequence whose fp8 caches hold 0 .. p1 - 1: the
// rows of `keep` against an FP64 model of its rule (dsa.h: queries and softmax weights rounded to e4m3, chunks of 32
// keys, the units of the weights growing with them), their distance from the exact form's rows, the same bits in
// launches of their own (1 row; the last 7), and its q8 and a4 outputs against kern/prod's quantizers of its out16.
// dead: this position's row is skipped (pos -1).
void check_att8(Dev& D, const Seq& q, int p0, int p1, const std::vector<int>& keep, int dead = -1) {
    const int n = p1 - p0;
    std::vector<GenRow> g(n);
    for (int i = 0; i < n; ++i) g[i] = gen_row(q, p0 + i);
    gen(D, g);
    CK(cudaStreamSynchronize(D.s));
    for (int i = 0; i < n; ++i) D.rows[i] = Row{q.base, p0 + i == dead ? -1 : p0 + i};
    const size_t nq = (size_t)n * kQ;
    auto launch_rows = [&](bool att8, int r0, int m, auto&& set) {   // rows r0 .. r0 + m - 1 into the outputs' rows 0 ..
        Layer L = make_layer(D, KvFmt::fp8, Fmt::f32, D.sp);
        L.att8 = att8;
        L.q = static_cast<const float*>(L.q) + (size_t)r0 * L.ld_q, L.k = static_cast<const float*>(L.k) + (size_t)r0 * L.ld_k;
        L.v = static_cast<const float*>(L.v) + (size_t)r0 * L.ld_v, L.ik = static_cast<const float*>(L.ik) + (size_t)r0 * L.ld_ik;
        L.iq = static_cast<const float*>(L.iq) + (size_t)r0 * L.ld_iq, L.iw = static_cast<const float*>(L.iw) + (size_t)r0 * L.ld_iw;
        set(L);
        CK(cudaMemsetAsync(D.out, 0xFF, nq * 4, D.s));
        CK(prompt(L, D.rows_d + r0, m, p1, D.s));
        CK(cudaStreamSynchronize(D.s));
        CK(cudaGetLastError());
    };
    const auto as_is = [](Layer&) {};
    launch_rows(false, 0, n, as_is);
    const std::vector<float> exact = down(D.out, nq);
    launch_rows(true, 0, n, as_is);
    const std::vector<float> got = down(D.out, nq);
    const std::vector<int32_t> sel = down(D.sp.sel, (size_t)n * kTopK);
    const HostCache H = fetch(D, q, p1, KvFmt::fp8);
    auto code = [&](int p, int half, int i) { return (double)e4m3_val(H.kv[(size_t)p * kKvRow8 + 256 * half + i]); };
    auto scale = [&](int p, int k) {
        float f;
        std::memcpy(&f, &H.kv[(size_t)p * kKvRow8 + 512 + 4 * k], 4);
        return (double)f;
    };
    double worst = 0, l2 = 0, l2max = 0;
    for (const int pos : keep) {
        const int r = pos - p0, len = std::min(pos + 1, kTopK);
        auto key = [&](int i) { return pos >= kTopK ? sel[(size_t)r * kTopK + i] : i; };
        const std::vector<float> in = down(D.inf + (size_t)r * kLdIn + kOffQ, kQ);
        double big = 0, err = 0, num = 0, den = 0;
        for (int h = 0; h < kHeads; ++h) {
            double qc[256];
            float am = 0;
            for (int i = 0; i < 256; ++i) am = std::max(am, std::fabs(in[h * 256 + i]));
            const float qs = am > 0 ? pow2_scale(am) : 1.0f;
            for (int i = 0; i < 256; ++i) qc[i] = (double)e4m3_val(e4m3_enc(in[h * 256 + i] / qs)) * qs;
            double M = -1e30, l = 0, U[2] = {0, 0}, O[256] = {};
            for (int c = 0; c * 32 < len; ++c) {
                double sc[32], mx = -1e30, uc[2] = {0, 0};
                const int m = std::min(32, len - c * 32);
                for (int j = 0; j < 32; ++j) {   // a chunk's missing keys: position 0's scales count for the unit
                    const int k = j < m ? key(c * 32 + j) : 0;
                    uc[0] = std::max(uc[0], scale(k, 2)), uc[1] = std::max(uc[1], scale(k, 3));
                    if (j >= m) continue;
                    double a = 0, b = 0;
                    for (int i = 0; i < 128; ++i) a += qc[i] * code(k, 0, i), b += qc[128 + i] * code(k, 0, 128 + i);
                    sc[j] = (a * scale(k, 0) + b * scale(k, 1)) / 16 * 1.4426950408889634;
                    mx = std::max(mx, sc[j]);
                }
                const double mn = std::max(M, mx), al = std::exp2(M - mn);
                const double un[2] = {std::max(U[0], uc[0]), std::max(U[1], uc[1])};
                for (int i = 0; i < 256; ++i) O[i] *= al * U[i >> 7] / un[i >> 7];
                l *= al, M = mn, U[0] = un[0], U[1] = un[1];
                for (int j = 0; j < m; ++j) {
                    const int k = key(c * 32 + j);
                    const double pr = std::exp2(sc[j] - M);
                    l += pr;
                    for (int hf = 0; hf < 2; ++hf) {
                        const double pc = e4m3_val(e4m3_enc((float)(pr * scale(k, 2 + hf) / U[hf] * 256)));
                        if (pc != 0)
                            for (int i = 128 * hf; i < 128 * hf + 128; ++i) O[i] += pc * code(k, 1, i);
                    }
                }
            }
            for (int i = 0; i < 256; ++i) {
                const double o = O[i] * U[i >> 7] / 256 / l;
                const double d = got[(size_t)r * kQ + h * 256 + i], x = exact[(size_t)r * kQ + h * 256 + i];
                big = std::max(big, std::fabs(o)), err = std::max(err, std::fabs(o - d));
                num += (d - x) * (d - x), den += x * x;
            }
        }
        worst = std::max(worst, err / big);
        l2 += std::sqrt(num / den) / (double)keep.size(), l2max = std::max(l2max, std::sqrt(num / den));
    }
    check(worst < 1e-3, "%s: att8, rows %d..%d: the FP64 model of its rule, max error %.2e of the row's largest |o|; from the exact "
          "form: relative l2 %.3f mean, %.3f worst", q.name, p0, p1 - 1, worst, l2, l2max);
    if (dead >= 0) {
        bool untouched = true;
        for (int c = 0; c < kQ; ++c) untouched = untouched && std::isnan(got[(size_t)(dead - p0) * kQ + c]);
        check(untouched, "%s: att8, the skipped row %d untouched", q.name, dead);
    }
    // The same bits in other launches: every row of `keep` alone, the last 7 rows together (the exact form splits there).
    bool alone = true;
    auto same_as_got = [&](int r0, int m) {
        const std::vector<float> o = down(D.out, (size_t)m * kQ);
        return std::memcmp(o.data(), &got[(size_t)r0 * kQ], o.size() * 4) == 0;
    };
    for (const int pos : keep) {
        launch_rows(true, pos - p0, 1, as_is);
        alone = alone && same_as_got(pos - p0, 1);
    }
    launch_rows(true, n - 7, 7, as_is);
    check(alone && same_as_got(n - 7, 7), "%s: att8, rows alone and the last 7 rows == the rows of the launch of %d, bit for bit", q.name, n);
    // out16, and the W8A8 group codes and the A4 rows of it (kern/prod's passes over out16; a skipped row has none)
    launch_rows(true, 0, n, [&](Layer& L) { L.out = nullptr, L.out16 = D.out16, L.ld_out16 = kQ; });
    const std::vector<uint16_t> o16 = down(D.out16, nq);
    size_t bad = 0;
    for (size_t i = 0; i < nq; ++i) bad += !std::isnan(got[i]) && o16[i] != f2bf(got[i]);
    const size_t live = dead >= 0 ? (size_t)(dead - p0) : (size_t)n;   // rows before the skipped one
    const int ld4 = (fp4::kern::a4_row_bytes(kQ) + 15) & ~15;
    int8_t *q8r = dalloc<int8_t>(nq), *q8g = dalloc<int8_t>(nq);
    uint8_t *a4r = dalloc<uint8_t>((size_t)n * ld4), *a4g = dalloc<uint8_t>((size_t)n * ld4);
    float *sr = dalloc<float>(nq / 32), *sg = dalloc<float>(nq / 32), *ur = dalloc<float>(n), *ug = dalloc<float>(n);
    CK(cudaMemset(a4r, 0, (size_t)n * ld4));
    CK(cudaMemset(a4g, 0, (size_t)n * ld4));
    CK(fp4::kern::prod8g_quantize(fp4::kern::XFmt::x16, D.out16, kQ, kQ, q8r, kQ, sr, n, nullptr, D.s, false));
    CK(fp4::kern::prod_a4_quantize(false, D.out16, kQ, kQ, a4r, ld4, ur, n, nullptr, D.s, false));
    launch_rows(true, 0, n, [&](Layer& L) { L.out = nullptr, L.q8 = q8g, L.ld_q8 = kQ, L.xs8 = sg; });
    launch_rows(true, 0, n, [&](Layer& L) { L.out = nullptr, L.a4 = a4g, L.ld_a4 = ld4, L.a4u = ug; });
    const bool same = down(q8r, live * kQ) == down(q8g, live * kQ) && down(sr, live * kQ / 32) == down(sg, live * kQ / 32) &&
                      down(a4r, live * ld4) == down(a4g, live * ld4) && down(ur, live) == down(ug, live);
    check(bad == 0 && same, "%s: att8, rows %d..%d: out16 == bf16(out) (%zu off); q8 == prod8g_quantize(out16), a4 == "
          "prod_a4_quantize(out16)", q.name, p0, p1 - 1, bad);
    for (void* p : {(void*)q8r, (void*)q8g, (void*)a4r, (void*)a4g, (void*)sr, (void*)sg, (void*)ur, (void*)ug}) CK(cudaFree(p));
}

// ---- the checks ----
void checks(Dev& D) {
    std::printf("checks\n");
    // Sequences in their own slot ranges.
    static const Seq A{"A random 5000", 101, 0, 0, 1};
    static const Seq B{"B ties 3000", 202, 6000, 1, 500};
    static const Seq C1{"C1 one key 9000", 303, 10000, 2, 1};
    static const Seq C2{"C2 near-equal keys 12000", 404, 20000, 3, 1};
    static const Seq E{"E fp8 KV 3000", 505, 33000, 0, 1};
    static const Seq F{"F long 65536", 606, 40000, 0, 1};

    // A: prompt 0..4999 in chunks of 1024; rows checked at the boundaries and spread over the range.
    {
        std::vector<int> keep = {0, 1, 63, 64, 100, 1023, 1024, 2046, 2047, 2048, 2049, 2050, 3071, 3072, 4000, 4998, 4999};
        for (int p = 37; p < 5000; p += 211) keep.push_back(p);
        const auto t0 = std::chrono::steady_clock::now();
        auto recs = run_prompt(D, A, 0, 5000, keep);
        HostCache H = fetch(D, A, 5000);
        Acc acc;
        for (auto& r : recs) check_append(D, H, r, acc), check_row(H, r, acc);
        std::printf(" %s: %zu rows checked (%.1f s)\n", A.name, recs.size(),
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        report(A.name, acc);

        // decode == prompt, bit for bit (decode: split attention, fused histogram; prompt: one CTA per row)
        std::vector<std::pair<const Seq*, int>> rr = {{&A, 2047}, {&A, 2048}, {nullptr, -1}, {&A, 4000}, {&A, 4999}};
        auto dec = run(D, Kind::decode, rr, {0, 1, 2, 3, 4});
        bool same = true, same_sel = true;
        for (const auto& d : dec) {
            if (!d.seq) continue;
            const RowRec* p = find(recs, d.pos);
            same = same && p && same_bits(p->out, d.out);
            if (d.pos >= kTopK) same_sel = same_sel && p && p->sel == d.sel;
        }
        check(same && same_sel, "A: decode rows (2047, 2048, 4000, 4999) == their prompt rows bit for bit (out, sel)");
        bool sentinel = true;
        for (float x : dec[2].out) sentinel = sentinel && std::isnan(x);
        check(sentinel, "A: skipped row (pos -1) in a decode batch: output untouched");
        // the split form of prompt (few rows) and bf16 inputs give the same bits
        auto few = run_prompt(D, A, 4990, 5000, {4998, 4999});
        bool s1 = true;
        for (auto& r : few) s1 = s1 && same_bits(r.out, find(recs, r.pos)->out);
        check(s1, "A: prompt of 10 rows (split attention) == the 1024-row chunk's rows bit for bit");
        RunOpt ob;
        ob.in = Fmt::bf16;
        auto bf = run_prompt(D, A, 3072, 4096, {3072, 4000}, ob);
        bool s2 = true;
        for (auto& r : bf) s2 = s2 && same_bits(r.out, find(recs, r.pos)->out);
        check(s2, "A: bf16 input rows == f32 input rows bit for bit");
        RunOpt o16;
        o16.out16 = true;
        auto d16 = run(D, Kind::decode, {{&A, 4999}, {&A, 100}}, {0, 1}, o16);
        bool s3 = true;
        for (auto& r : d16) {
            const RowRec* p = find(recs, r.pos);
            for (int c = 0; c < kQ; ++c) s3 = s3 && r.out[c] == rbf(p->out[c]);
        }
        check(s3, "A: out16 == bf16(out) (decode rows 4999, 100)");
        // append without queries (L.iq null) over rows 1990 .. 2109, across the dense limit: the cache bytes the
        // prompt's own append wrote, and the scratch's query rows left as they were (a sentinel)
        const HostCache H0 = fetch(D, A, 5000);
        CK(cudaMemset(D.sp.iq, 0xAB, (size_t)kPromptRows * kIq));
        CK(cudaMemset(D.sp.iw, 0xAB, (size_t)kPromptRows * kIdxHeads * 4));
        std::vector<std::pair<const Seq*, int>> rq;
        for (int p = 1990; p < 2110; ++p) rq.push_back({&A, p});
        RunOpt nq;
        nq.no_query = true;
        run(D, Kind::append, rq, {}, nq);
        const HostCache H1 = fetch(D, A, 5000);
        const std::vector<uint8_t> iq = down(D.sp.iq, (size_t)kPromptRows * kIq);
        const std::vector<float> iw = down(D.sp.iw, (size_t)kPromptRows * kIdxHeads);
        bool untouched = std::all_of(iq.begin(), iq.end(), [](uint8_t b) { return b == 0xAB; });
        uint32_t w0;
        std::memset(&w0, 0xAB, 4);
        for (float x : iw) {
            uint32_t u;
            std::memcpy(&u, &x, 4);
            untouched = untouched && u == w0;
        }
        check(H1.kv == H0.kv && H1.ikc == H0.ikc && H1.iks == H0.iks && untouched,
              "A: append without queries (rows 1990..2109): the prompt's cache bytes, the scratch's query rows untouched");

        // q8 (src/nano lever 47's int8 twin): the attention's W8A8 group codes == kern/prod prod8g_quantize of out16
        // (the pass they replace), one CTA per row (1024 rows, dense and sparse) and split + merge (10 rows), with and
        // without out16
        const size_t nv = (size_t)kPromptRows * kQ, ns = nv / 32;
        int8_t *q_ref = dalloc<int8_t>(nv), *q_got = dalloc<int8_t>(nv);
        float *s_ref = dalloc<float>(ns), *s_got = dalloc<float>(ns);
        for (const int n : {kPromptRows, 10}) {
            const int p0 = n == kPromptRows ? 1536 : 4990;
            std::vector<GenRow> g(n);
            for (int i = 0; i < n; ++i) g[i] = gen_row(A, p0 + i);
            gen(D, g);
            CK(cudaStreamSynchronize(D.s));
            for (int i = 0; i < n; ++i) D.rows[i] = Row{A.base, p0 + i};
            auto q8_run = [&](bool keep16, int8_t* q, float* xs) {
                Layer L = make_layer(D, KvFmt::bf16, Fmt::f32, D.sp);
                L.out = nullptr;
                L.out16 = keep16 ? D.out16 : nullptr, L.ld_out16 = kQ;
                L.q8 = q, L.ld_q8 = kQ, L.xs8 = xs;
                CK(prompt(L, D.rows_d, n, p0 + n, D.s));
                CK(cudaStreamSynchronize(D.s));
            };
            const size_t nq = (size_t)n * kQ;
            CK(cudaMemset(D.out16, 0, nq * 2));
            q8_run(true, nullptr, nullptr);
            const std::vector<uint16_t> o16 = down(D.out16, nq);
            CK(fp4::kern::prod8g_quantize(fp4::kern::XFmt::x16, D.out16, kQ, kQ, q_ref, kQ, s_ref, n, nullptr, D.s, false));
            CK(cudaStreamSynchronize(D.s));
            const std::vector<int8_t> qr = down(q_ref, nq);
            const std::vector<float> sr = down(s_ref, nq / 32);
            for (const bool keep16 : {true, false}) {
                CK(cudaMemset(D.out16, keep16 ? 0 : 0x77, nq * 2));
                CK(cudaMemset(q_got, 0x5A, nq));
                CK(cudaMemset(s_got, 0xFF, nq / 32 * 4));   // NaN: a scale left unwritten differs
                q8_run(keep16, q_got, s_got);
                const std::vector<int8_t> qg = down(q_got, nq);
                const std::vector<float> sg = down(s_got, nq / 32);
                const std::vector<uint16_t> og = down(D.out16, nq);
                const char* f = n == kPromptRows ? "one CTA per row, rows 1536..2559" : "split + merge, rows 4990..4999";
                const char* w = keep16 ? "with out16" : "q8 only";
                check(qg == qr, "A: q8 %s, %s: codes == prod8g_quantize(out16)", f, w);
                check(std::memcmp(sg.data(), sr.data(), sr.size() * 4) == 0, "A: q8 %s, %s: scales == prod8g_quantize(out16)", f, w);
                check(keep16 ? og == o16 : og == std::vector<uint16_t>(nq, 0x7777), "A: q8 %s, %s: %s", f, w,
                      keep16 ? "out16 == without q8" : "out16 untouched");
            }
        }
        CK(cudaFree(q_ref));
        CK(cudaFree(q_got));
        CK(cudaFree(s_ref));
        CK(cudaFree(s_got));

        // a4 (src/nano lever 47): the attention's A4 rows == kern/prod prod_a4_quantize of out16 (the pass they replace),
        // one CTA per row (1024 rows, dense and sparse), with and without out16; the split form refuses a4
        {
            const int ld4 = (fp4::kern::a4_row_bytes(kQ) + 15) & ~15, n = kPromptRows, p0 = 1536;
            const size_t nb = (size_t)n * ld4;
            uint8_t *a_ref = dalloc<uint8_t>(nb), *a_got = dalloc<uint8_t>(nb);
            float *u_ref = dalloc<float>(n), *u_got = dalloc<float>(n);
            std::vector<GenRow> g(n);
            for (int i = 0; i < n; ++i) g[i] = gen_row(A, p0 + i);
            gen(D, g);
            CK(cudaStreamSynchronize(D.s));
            for (int i = 0; i < n; ++i) D.rows[i] = Row{A.base, p0 + i};
            auto a4_run = [&](bool keep16, uint8_t* q, float* u, int rows) {
                Layer L = make_layer(D, KvFmt::bf16, Fmt::f32, D.sp);
                L.out = nullptr;
                L.out16 = keep16 ? D.out16 : nullptr, L.ld_out16 = kQ;
                L.a4 = q, L.ld_a4 = ld4, L.a4u = u;
                const cudaError_t e = prompt(L, D.rows_d, rows, p0 + rows, D.s);
                CK(cudaStreamSynchronize(D.s));
                return e;
            };
            const size_t nq = (size_t)n * kQ;
            CK(cudaMemset(D.out16, 0, nq * 2));
            CK(a4_run(true, nullptr, nullptr, n));
            const std::vector<uint16_t> o16 = down(D.out16, nq);
            CK(cudaMemset(a_ref, 0, nb));
            CK(fp4::kern::prod_a4_quantize(false, D.out16, kQ, kQ, a_ref, ld4, u_ref, n, nullptr, D.s, false));
            CK(cudaStreamSynchronize(D.s));
            const std::vector<uint8_t> ar = down(a_ref, nb);
            const std::vector<float> ur = down(u_ref, n);
            for (const bool keep16 : {true, false}) {
                CK(cudaMemset(D.out16, keep16 ? 0 : 0x77, nq * 2));
                CK(cudaMemset(a_got, 0, nb));   // the row padding past a4_row_bytes stays 0 in both
                CK(cudaMemset(u_got, 0xFF, n * 4));   // NaN: a unit left unwritten differs
                CK(a4_run(keep16, a_got, u_got, n));
                const std::vector<uint8_t> ag = down(a_got, nb);
                const std::vector<float> ug = down(u_got, n);
                const std::vector<uint16_t> og = down(D.out16, nq);
                const char* w = keep16 ? "with out16" : "a4 only";
                size_t bad = 0;
                for (size_t i = 0; i < nb; ++i) bad += ag[i] != ar[i];
                check(bad == 0, "A: a4 one CTA per row, rows 1536..2559, %s: A4 rows == prod_a4_quantize(out16) (%zu of %zu bytes off)", w, bad, nb);
                check(std::memcmp(ug.data(), ur.data(), ur.size() * 4) == 0, "A: a4 one CTA per row, %s: units == prod_a4_quantize(out16)", w);
                check(keep16 ? og == o16 : og == std::vector<uint16_t>(nq, 0x7777), "A: a4 one CTA per row, %s: %s", w,
                      keep16 ? "out16 == without a4" : "out16 untouched");
            }
            check(a4_run(true, a_got, u_got, 10) == cudaErrorInvalidValue, "A: a4 with the split form (10 rows): refused");
            CK(cudaGetLastError());
            CK(cudaFree(a_ref));
            CK(cudaFree(a_got));
            CK(cudaFree(u_ref));
            CK(cudaFree(u_got));
        }
    }

    // B: indexer keys repeat with period 500: every score of a row appears 6 times, the cut falls on equal scores.
    {
        std::vector<int> keep;
        for (int p = 2048; p < 3000; p += 59) keep.push_back(p);
        keep.push_back(2999);
        zero_stats(D);
        auto recs = run_prompt(D, B, 0, 3000, keep);
        const auto st = stats(D.sp);
        HostCache H = fetch(D, B, 3000);
        Acc acc;
        for (auto& r : recs) check_append(D, H, r, acc), check_row(H, r, acc);
        std::printf(" %s: %zu rows checked; prompt select: %u rows, %u further passes in all, %u cut on an exact "
                    "value, largest first list %u\n",
                    B.name, recs.size(), st[0], st[1], st[2], st[3]);
        report(B.name, acc);
        auto dec = run(D, Kind::decode, {{&B, 2999}}, {0});
        check(dec[0].sel == find(recs, 2999)->sel && same_bits(dec[0].out, find(recs, 2999)->out),
              "B: decode row 2999 == prompt row bit for bit");
    }

    // C1: one indexer key for every position: all scores equal, the bin refines to one value, the first 2048 win.
    // C2: one key + 2 % noise: scores in a narrow range (global refine passes, then candidates).
    for (const Seq* q : {&C1, &C2}) {
        const int n = q == &C1 ? 9000 : 12000;
        fill(D, *q, 0, n - 16);
        zero_stats(D);
        auto recs = run_prompt(D, *q, n - 16, n, {n - 16, n - 9, n - 1});
        const auto stp = stats(D.sp);
        CK(cudaMemset(D.sd.stats, 0, 16));   // the reference-score decodes above counted too
        auto dec = run(D, Kind::decode, {{q, n - 1}}, {0});
        const auto std_ = stats(D.sd);
        HostCache H = fetch(D, *q, n);
        Acc acc;
        for (auto& r : recs) check_append(D, H, r, acc), check_row(H, r, acc);
        std::printf(" %s: select (prompt rows / decode row): %u / %u rows, %u / %u further passes (decode: refined over "
                    "all scores), %u / %u cut on an exact value, largest first list / bin %u / %u\n",
                    q->name, stp[0], std_[0], stp[1], std_[1], stp[2], std_[2], stp[3], std_[3]);
        report(q->name, acc);
        if (q == &C1) {
            bool first = true;
            for (int i = 0; i < kTopK; ++i) first = first && dec[0].sel[i] == i;
            check(first, "C1: all scores equal -> positions 0..2047 selected (decode)");
        }
        check(dec[0].sel == find(recs, n - 1)->sel && same_bits(dec[0].out, find(recs, n - 1)->out),
              "%s: decode row == prompt row bit for bit", q->name);
    }

    // E: FP8 KV cache (528-byte rows).
    {
        RunOpt o8;
        o8.kvf = KvFmt::fp8;
        std::vector<int> keep = {0, 500, 2047, 2048, 2500, 2999};
        auto recs = run_prompt(D, E, 0, 3000, keep, o8);
        HostCache H = fetch(D, E, 3000, KvFmt::fp8);
        Acc acc;
        for (auto& r : recs) check_append(D, H, r, acc), check_row(H, r, acc);
        report(E.name, acc);
        auto dec = run(D, Kind::decode, {{&E, 2999}, {&E, 2047}}, {0, 1}, o8);
        bool same = true;
        for (auto& d : dec) same = same && same_bits(d.out, find(recs, d.pos)->out);
        check(same, "E: fp8 KV decode rows == prompt rows bit for bit");
        // att8 (src/nano lever 25) over the same rows: 0 .. 1023 dense, 1536 .. 2559 dense and sparse, the last launch
        // 1000 rows
        check_att8(D, E, 0, 1024, {0, 1, 31, 32, 33, 500, 1023});
        check_att8(D, E, 1536, 2560, {1536, 2045, 2046, 2047, 2048, 2051, 2559});
        check_att8(D, E, 2000, 3000, {2000, 2998, 2999}, /*dead=*/2997);
    }

    // F: 65,536 positions filled by append; a decode batch of rows from F, A and a dense row.
    {
        const int n = 65536;
        const auto t0 = std::chrono::steady_clock::now();
        fill(D, F, 0, n - 1);
        auto dec = run(D, Kind::decode, {{&F, n - 1}, {&A, 4999}, {&F, 30000}, {&A, 64}}, {0, 1, 2, 3});
        HostCache H = fetch(D, F, n), HA = fetch(D, A, 5000);
        Acc acc, accA;
        check_append(D, H, dec[0], acc), check_row(H, dec[0], acc);
        check_append(D, H, dec[2], acc), check_row(H, dec[2], acc);
        check_row(HA, dec[1], accA), check_row(HA, dec[3], accA);
        std::printf(" %s: decode batch checked (%.1f s)\n", F.name,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        report(F.name, acc);
        report("F batch: A rows 4999, 64", accA);
    }

    // G: long random prompt rows (slots 0 .. 399,999, over the sequences above): the threshold from block maxima of
    // every size (1 .. 32 keys), rows on both sides of the dense limit (6,144 keys) and of block-size steps (32,768,
    // 65,536, 131,072), rows of 140,000 keys and of 400,000 (past the cut's position bitmap: sorted instead).
    {
        static const Seq G{"G long prompts", 808, 0, 0, 1};
        const int n = 400000;
        const auto t0 = std::chrono::steady_clock::now();
        fill(D, G, 0, n);
        HostCache H = fetch(D, G, n);
        zero_stats(D);
        Acc acc;
        size_t nrec = 0;
        struct Chunk {
            int p0, p1;
            std::vector<int> keep;
        };
        const Chunk chunks[] = {{6100, 6200, {6142, 6143, 6144, 6199}},
                                {32700, 32800, {32766, 32767, 32799}},
                                {65500, 65600, {65534, 65535, 65599}},
                                {131000, 131100, {131071, 131072, 131099}},
                                {139900, 140000, {139963, 139999}},
                                {n - 100, n, {n - 37, n - 1}}};
        uint32_t st[4] = {0, 0, 0, 0};
        for (const Chunk& c : chunks) {
            auto recs = run_prompt(D, G, c.p0, c.p1, c.keep);
            const auto s4 = stats(D.sp);
            for (int i = 0; i < 4; ++i) st[i] = s4[i];
            for (auto& r : recs) check_append(D, H, r, acc), check_row(H, r, acc);
            nrec += recs.size();
        }
        std::printf(" %s: %zu rows checked (%.1f s); prompt select: %u rows, %u further passes in all, %u cut on an exact "
                    "value, largest first list %u\n",
                    G.name, nrec, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), st[0],
                    st[1], st[2], st[3]);
        report(G.name, acc);
    }

    // Z: every score <= 0, half of them exactly 0 (one query for the four heads, negative head weights): the top 2048
    // of a row are the first 2048 zero-score keys, a tie far wider than a candidate list; counted by position in pass 2,
    // one further pass cuts it. H: rows of one chunk select heavily overlapping key sets (one indexer query + 10 %
    // noise per row, as neighbouring tokens of real text do), the case the attention timings below also measure.
    // Both over slots 0 .. 139,999 (G's, no longer needed).
    {
        static const Seq Z{"Z zero ties 140000", 1001, 0, 0, 1, -1.0f, 1};
        static const Seq Hc{"H correlated 140000", 1002, 0, 0, 1, 0.1f, 0};
        const int n = 140000;
        for (const Seq* q : {&Z, &Hc}) {
            const auto t0 = std::chrono::steady_clock::now();
            fill(D, *q, 0, n - 100);
            zero_stats(D);
            auto recs = run_prompt(D, *q, n - 100, n, {n - 100, n - 51, n - 50, n - 1});
            const auto st = stats(D.sp);
            HostCache H = fetch(D, *q, n);
            Acc acc;
            for (auto& r : recs) check_append(D, H, r, acc), check_row(H, r, acc);
            int common = 0;
            {
                const RowRec *x = find(recs, n - 51), *y = find(recs, n - 50);
                std::vector<int32_t> both;
                std::set_intersection(x->sel.begin(), x->sel.end(), y->sel.begin(), y->sel.end(), std::back_inserter(both));
                common = (int)both.size();
            }
            std::printf(" %s: %zu rows checked (%.1f s); prompt select: %u rows, %u further passes in all, largest first "
                        "list %u; neighbouring rows share %d of 2048 keys\n",
                        q->name, recs.size(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                        st[0], st[1], st[3], common);
            report(q->name, acc);
            if (q == &Z) check(st[1] <= st[0], "Z: the tie at 0 cut with at most one further pass per row (%u passes, %u rows)",
                               st[1], st[0]);
            // The same rows on carve_prompt's scratch (no decode share, block maxima and candidates in one piece),
            // filled with 0xFF before each launch: nothing may depend on it starting zeroed. 100 rows in one launch,
            // then 10 (no split form without the decode share: the per-row form, the same bits).
            {
                void* pb = nullptr;
                const size_t bytes = prompt_scratch_bytes(kPromptRows, kPromptCtx);
                CK(cudaMalloc(&pb, bytes));
                const Scratch ps = carve_prompt(pb, kPromptRows, kPromptCtx);
                RunOpt po;
                po.scp = &ps;
                bool same = true;
                for (int rows : {100, 10}) {
                    CK(cudaMemsetAsync(pb, 0xFF, bytes, D.s));
                    std::vector<std::pair<const Seq*, int>> rr;
                    std::vector<int> keep;
                    for (int p = n - rows; p < n; ++p) keep.push_back((int)rr.size()), rr.push_back({q, p});
                    auto pr = run(D, Kind::prompt, rr, keep, po);
                    for (const RowRec& r : pr) {
                        const RowRec* x = find(recs, r.pos);
                        if (x) same = same && x->sel == r.sel && same_bits(x->out, r.out);
                    }
                }
                check(same, "%s: carve_prompt scratch full of 0xFF, launches of 100 and 10 rows == the zeroed scratch's "
                            "rows bit for bit (sel, out; %.0f MB, %.0f KB per row)",
                      q->name, bytes / 1e6, bytes / 1e3 / kPromptRows);
                CK(cudaFree(pb));
            }
            {
                RunOpt o8;
                o8.kvf = KvFmt::fp8;
                fill(D, *q, 0, n - 100, o8);
                check_att8(D, *q, n - 100, n, {n - 100, n - 51, n - 50, n - 1});
            }
        }
    }
}

// ---- timings ----
void speed(Dev& D) {
    std::printf("speed (decode, 1 row, one layer; laptop as it is)\n");
    static const Seq T{"T", 707, 0, 0, 1};
    fill(D, T, 0, kDecCtx);
    const size_t nflush = (size_t)64 << 20;   // 256 MB
    float* flush = dalloc<float>(nflush);
    CK(cudaMemset(flush, 0, nflush * 4));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    {
        float best = 1e9f;
        for (int it = 0; it < 4; ++it) {
            CK(cudaEventRecord(e0, D.s));
            read_kernel<<<48 * 8, 256, 0, D.s>>>(reinterpret_cast<const float4*>(flush), nflush / 4, flush);
            CK(cudaEventRecord(e1, D.s));
            CK(cudaEventSynchronize(e1));
            float ms;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            best = std::min(best, ms);
        }
        std::printf("  read bandwidth now: %.0f GB/s (256 MB, best of 4)\n", (double)nflush * 4 / (best * 1e-3) / 1e9);
    }
    Marks mk;
    mk.n = 6;
    for (auto& e : mk.ev) CK(cudaEventCreate(&e));
    auto med = [](std::vector<float> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    for (int ctx : {32768, 131072}) {
        gen(D, {gen_row(T, ctx - 1)});
        CK(cudaStreamSynchronize(D.s));
        D.rows[0] = Row{T.base, ctx - 1};
        Layer L = make_layer(D, KvFmt::bf16, Fmt::f32, D.sd);
        // Cold L2 two ways: evicted by reading 256 MB (clean lines, as after a layer's weight reads) and by writing
        // 256 MB (dirty lines: every line the decode brings in first costs a write-back).
        auto evict = [&](bool dirty) {
            if (dirty) flush_kernel<<<192, 256, 0, D.s>>>(flush, nflush, 1.0f);
            else read_kernel<<<48 * 8, 256, 0, D.s>>>(reinterpret_cast<const float4*>(flush), nflush / 4, flush);
        };
        // Timed as captured graphs, as the engine runs them (direct launches on Windows leave the GPU waiting for
        // the CPU between kernels).
        auto capture = [&](bool pdl) {
            cudaGraph_t g;
            cudaGraphExec_t x;
            CK(cudaStreamBeginCapture(D.s, cudaStreamCaptureModeThreadLocal));
            CK(decode(L, D.rows_d, 1, ctx, D.s, pdl));
            CK(cudaStreamEndCapture(D.s, &g));
            CK(cudaGraphInstantiate(&x, g, 0));
            CK(cudaGraphDestroy(g));
            return x;
        };
        cudaGraphExec_t gp = capture(true);
        std::vector<float> tot, totd, part[6];
        for (int it = 0; it < 24; ++it) {
            const bool dirty = it & 1;
            evict(dirty);
            CK(cudaEventRecord(e0, D.s));
            CK(cudaGraphLaunch(gp, D.s));
            CK(cudaEventRecord(e1, D.s));
            CK(cudaEventSynchronize(e1));
            float ms;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            if (it >= 4) (dirty ? totd : tot).push_back(ms * 1000);
        }
        L.marks = &mk;
        cudaGraphExec_t gs = capture(false);
        L.marks = nullptr;
        for (int it = 0; it < 12; ++it) {
            evict(false);
            CK(cudaEventRecord(e0, D.s));
            CK(cudaGraphLaunch(gs, D.s));
            CK(cudaEventRecord(e1, D.s));
            CK(cudaEventSynchronize(e1));
            float prev = 0;
            for (int i = 0; i < 6; ++i) {
                float ms;
                CK(cudaEventElapsedTime(&ms, e0, mk.ev[i]));
                if (it >= 2) part[i].push_back((ms - prev) * 1000);
                prev = ms;
            }
        }
        CK(cudaGraphExecDestroy(gp));
        CK(cudaGraphExecDestroy(gs));
        std::sort(tot.begin(), tot.end());
        std::sort(totd.begin(), totd.end());
        CK(cudaMemset(D.sd.stats, 0, 16));
        CK(decode(L, D.rows_d, 1, ctx, D.s, true));
        CK(cudaStreamSynchronize(D.s));
        const auto st = stats(D.sd);
        std::printf("  ctx %6d: candidates in the cut's bin: %u (refined over all scores: %u)\n", ctx, st[3], st[1]);
        const double idx_mb = (double)ctx * 132 / 1e6, sc = med(part[1]);
        std::printf("  ctx %6d, graph, cold L2 (clean): decode %.1f us best, %.1f median (PDL); cold L2 (dirty): %.1f best, "
                    "%.1f median\n",
                    ctx, tot[0], med(tot), totd[0], med(totd));
        std::printf("  ctx %6d, graph, cold L2 (clean), stages without PDL (medians): append %.1f, score %.1f (%.1f MB of "
                    "indexer keys: %.0f GB/s), filter %.1f, cut %.1f, attend %.1f us (each with its launch gap; the merge's own "
                    "event fires late in this setup, it is in the total)\n",
                    ctx, med(part[0]), sc, idx_mb, idx_mb / sc * 1e3, med(part[2]), med(part[3]), med(part[4]));
    }
    CK(cudaFree(flush));
}

// Prompt timings: one layer, one chunk of T rows at the end of a context of ctx positions (caches before it filled),
// prompt() as a whole (append, scores, selection, attention). Cold L2 by a 256 MB read before each run.
// Engine-like options (all 0: the table above): only_t / only_ctx any T <= 8192, ctx <= 131072; cap: the launches'
// ctx_cap (the engine passes its whole context); piece: the chunk in launches of this many rows (the engine's dsa
// piece, forward.cpp); kvsel 8 / 16: that KV format only.
struct POpt {
    int cap = 0, piece = 0, kvsel = 0;
    bool att8 = false;       // Layer::att8 (A=1)
    bool pscratch = false;   // carve_prompt's scratch (the engine's prompt launches) instead of carve's
};
void pspeed(Dev& D, int only_t, int only_ctx, float qnoise, int qmode, const POpt& po = {}) {
    std::printf("prompt speed (one layer, chunk of T rows at the end of the context; laptop as it is)%s%s\n",
                qnoise >= 0 ? "; correlated selections (one indexer query for all rows + noise)" : "",
                qmode == 1 ? "; every row a tie at score 0" : "");
    const Seq P{"P", 909, 0, 0, 1, qnoise, qmode};
    fill(D, P, 0, kDecCtx);
    RunOpt o8;
    o8.kvf = KvFmt::fp8;
    fill(D, P, 0, kDecCtx, o8);
    const size_t nflush = (size_t)64 << 20;
    float* flush = dalloc<float>(nflush);
    CK(cudaMemset(flush, 0, nflush * 4));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    Marks mk;
    mk.n = 5;
    for (auto& e : mk.ev) CK(cudaEventCreate(&e));
    // Clocks up first: half a second of reads (the laptop's GPU otherwise starts some runs about 20 % slower).
    for (auto t0 = std::chrono::steady_clock::now(); std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(500);) {
        read_kernel<<<48 * 8, 256, 0, D.s>>>(reinterpret_cast<const float4*>(flush), nflush / 4, flush);
        CK(cudaStreamSynchronize(D.s));
    }
    std::vector<int> ts = {512, 2048, 8192}, cs = {4096, 32768, 131072};
    if (only_t) ts = {std::clamp(only_t, 1, kMaxRows)};
    if (only_ctx) cs = {std::clamp(only_ctx, 1, kDecCtx)};
    for (int T : ts) {
      for (KvFmt kvf : {KvFmt::bf16, KvFmt::fp8}) {
        if (po.kvsel == 8 && kvf != KvFmt::fp8) continue;
        if (po.kvsel == 16 && kvf != KvFmt::bf16) continue;
        if (!po.kvsel && kvf == KvFmt::fp8 && T != 2048) continue;   // the KV format only changes attention: one chunk size
        for (int ctx : cs) {
            if (T > ctx) continue;
            const int cap = std::clamp(po.cap, ctx, kSlots);   // the launches' ctx_cap
            const int pc = po.piece > 0 ? std::min(po.piece, T) : T;   // rows per launch
            const size_t bytes = po.pscratch ? prompt_scratch_bytes(pc, cap) : scratch_bytes(pc, cap);
            void* sb = nullptr;
            CK(cudaMalloc(&sb, bytes));
            CK(cudaMemset(sb, po.pscratch ? 0xFF : 0, bytes));
            const Scratch sc = po.pscratch ? carve_prompt(sb, pc, cap) : carve(sb, pc, cap);
            std::vector<GenRow> g(T);
            for (int i = 0; i < T; ++i) g[i] = gen_row(P, ctx - T + i);
            gen(D, g);
            CK(cudaStreamSynchronize(D.s));
            for (int i = 0; i < T; ++i) D.rows[i] = Row{P.base, ctx - T + i};
            Layer L = make_layer(D, kvf, Fmt::f32, sc);
            L.att8 = po.att8 && kvf == KvFmt::fp8;
            // The chunk in launches of pc rows, each with its rows' slice of the inputs, outputs and row table.
            auto run_chunk = [&](bool pdl, bool sync_each) {
                for (int r0 = 0; r0 < T; r0 += pc) {
                    Layer Lp = L;
                    const size_t off = (size_t)r0 * kLdIn * 4;
                    auto sh = [&](const void* p) { return (const void*)((const uint8_t*)p + off); };
                    Lp.q = sh(L.q), Lp.k = sh(L.k), Lp.v = sh(L.v), Lp.ik = sh(L.ik), Lp.iq = sh(L.iq), Lp.iw = sh(L.iw);
                    Lp.out = L.out + (size_t)r0 * kQ;
                    CK(prompt(Lp, D.rows_d + r0, std::min(pc, T - r0), cap, D.s, pdl));
                    if (sync_each) CK(cudaStreamSynchronize(D.s));
                }
            };
            auto evict = [&] {
                read_kernel<<<48 * 8, 256, 0, D.s>>>(reinterpret_cast<const float4*>(flush), nflush / 4, flush);
            };
            run_chunk(true, false);   // warm-up (attributes, first touch)
            CK(cudaStreamSynchronize(D.s));
            float best = 1e30f;
            const int reps = T * (double)ctx > 3e8 ? 3 : 8;
            for (int it = 0; it < reps; ++it) {
                evict();
                CK(cudaEventRecord(e0, D.s));
                run_chunk(true, false);
                CK(cudaEventRecord(e1, D.s));
                CK(cudaEventSynchronize(e1));
                float ms;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                best = std::min(best, ms);
            }
            // Stages per launch, summed over the chunk's launches (each launch timed on its own, no PDL).
            float st[5] = {1e30f, 1e30f, 1e30f, 1e30f, 1e30f};
            for (int it = 0; it < reps; ++it) {
                evict();
                float sum[5] = {};
                for (int r0 = 0; r0 < T; r0 += pc) {
                    Layer Lp = L;
                    const size_t off = (size_t)r0 * kLdIn * 4;
                    auto sh = [&](const void* p) { return (const void*)((const uint8_t*)p + off); };
                    Lp.q = sh(L.q), Lp.k = sh(L.k), Lp.v = sh(L.v), Lp.ik = sh(L.ik), Lp.iq = sh(L.iq), Lp.iw = sh(L.iw);
                    Lp.out = L.out + (size_t)r0 * kQ;
                    Lp.marks = &mk;
                    CK(cudaEventRecord(e0, D.s));
                    CK(prompt(Lp, D.rows_d + r0, std::min(pc, T - r0), cap, D.s, false));
                    CK(cudaEventRecord(e1, D.s));
                    CK(cudaEventSynchronize(e1));
                    float prev = 0;
                    for (int i = 0; i < 5; ++i) {
                        float ms;
                        CK(cudaEventElapsedTime(&ms, e0, mk.ev[i]));
                        sum[i] += ms - prev;
                        prev = ms;
                    }
                }
                for (int i = 0; i < 5; ++i) st[i] = std::min(st[i], sum[i]);
            }
            CK(cudaGetLastError());
            const double per_tok = best * 1e3 / T;   // us per token, one layer
            std::printf("  %s T %5d ctx %6d: %8.2f ms per chunk = %6.2f us per token and layer, x 8 layers %7.1f us "
                        "(%6.0f tok/s for the DSA layers alone); stages (no PDL, best): append %.2f, pass 1 + threshold "
                        "%.2f, pass 2 %.2f, cuts + further passes %.2f, attend %.2f ms; scratch %.0f MB",
                        kvf == KvFmt::bf16 ? "kv bf16" : "kv fp8 ", T, ctx, best, per_tok, 8 * per_tok,
                        1e6 / (8 * per_tok), st[0], st[1], st[2], st[3], st[4], bytes / 1e6);
            if (cap != ctx || pc != T) std::printf("; ctx_cap %d, %d launches of %d rows", cap, (T + pc - 1) / pc, pc);
            if (po.pscratch) std::printf("; carve_prompt");
            if (L.att8) std::printf("; att8");
            std::printf("\n");
            if (ctx > kTopK && sc.stats && pc == T) {
                CK(cudaMemset(sc.stats, 0, 16));
                CK(prompt(L, D.rows_d, T, cap, D.s, true));
                CK(cudaStreamSynchronize(D.s));
                const auto ss = stats(sc);
                std::printf("    select: %u rows, %u further passes in all, largest first list %u\n", ss[0], ss[1], ss[3]);
            }
            if (ctx > kTopK && pc == T) {
                // How much neighbouring rows' selections share (real text: much; independent queries: little).
                const std::vector<int32_t> sel = down(sc.sel, (size_t)T * kTopK);
                auto common = [&](int a, int b) {
                    const int32_t *x = &sel[(size_t)a * kTopK], *y = &sel[(size_t)b * kTopK];
                    int i = 0, j = 0, n = 0;
                    while (i < kTopK && j < kTopK) {
                        if (x[i] == y[j]) ++n, ++i, ++j;
                        else if (x[i] < y[j]) ++i;
                        else ++j;
                    }
                    return n;
                };
                double c1 = 0, c16 = 0, u16 = 0;
                int n1 = 0;
                for (int a = 0; a + 16 <= T; a += 64, ++n1) {
                    c1 += common(a, a + 1), c16 += common(a, a + 15);
                    std::vector<int32_t> un;
                    for (int r = a; r < a + 16; ++r) un.insert(un.end(), &sel[(size_t)r * kTopK], &sel[(size_t)r * kTopK] + kTopK);
                    std::sort(un.begin(), un.end());
                    u16 += (double)(std::unique(un.begin(), un.end()) - un.begin());
                }
                std::printf("    selections: rows 1 apart share %.0f of 2048 keys, 15 apart %.0f, first and last %d; union of 16 "
                            "consecutive rows %.0f keys\n",
                            c1 / n1, c16 / n1, common(0, T - 1), u16 / n1);
            }
            CK(cudaFree(sb));
        }
      }
    }
    CK(cudaFree(flush));
}

// Nsight Compute: the decode kernels at 128K, three times, cold L2 (ncu --launch-skip past the fill).
void prof(Dev& D) {
    static const Seq T{"T", 707, 0, 0, 1};
    fill(D, T, 0, kDecCtx);
    const size_t nflush = (size_t)64 << 20;
    float* flush = dalloc<float>(nflush);
    CK(cudaMemset(flush, 0, nflush * 4));
    gen(D, {gen_row(T, kDecCtx - 1)});
    CK(cudaStreamSynchronize(D.s));
    D.rows[0] = Row{T.base, kDecCtx - 1};
    Layer L = make_layer(D, KvFmt::bf16, Fmt::f32, D.sd);
    for (int it = 0; it < 3; ++it) {
        read_kernel<<<48 * 8, 256, 0, D.s>>>(reinterpret_cast<const float4*>(flush), nflush / 4, flush);
        CK(decode(L, D.rows_d, 1, kDecCtx, D.s, false));
    }
    CK(cudaStreamSynchronize(D.s));
    CK(cudaFree(flush));
    std::printf("prof: 3 decodes at %d done\n", kDecCtx);
}

}   // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool do_check = false, do_speed = false, do_prof = false, do_pspeed = false;
    int pspeed_t = 0, pspeed_ctx = 0, qmode = 0;
    float qnoise = -1.0f;
    POpt po;
    std::vector<std::vector<int>> runs;   // R=T,C,X,P[,S[,A]] (repeatable): pspeed runs of their own in one process
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "check")) do_check = true;
        else if (!std::strcmp(argv[i], "speed")) do_speed = true;
        else if (!std::strcmp(argv[i], "prof")) do_prof = true;
        else if (!std::strcmp(argv[i], "pspeed")) do_pspeed = true;
        else if (!std::strncmp(argv[i], "T=", 2)) pspeed_t = std::atoi(argv[i] + 2);
        else if (!std::strncmp(argv[i], "C=", 2)) pspeed_ctx = std::atoi(argv[i] + 2);
        else if (!std::strncmp(argv[i], "Q=", 2)) qnoise = (float)std::atof(argv[i] + 2);
        else if (!std::strncmp(argv[i], "Z=", 2)) qmode = std::atoi(argv[i] + 2);
        else if (!std::strncmp(argv[i], "X=", 2)) po.cap = std::atoi(argv[i] + 2);
        else if (!std::strncmp(argv[i], "P=", 2)) po.piece = std::atoi(argv[i] + 2);
        else if (!std::strncmp(argv[i], "A=", 2)) po.att8 = std::atoi(argv[i] + 2) != 0;
        else if (!std::strncmp(argv[i], "K=", 2)) po.kvsel = std::atoi(argv[i] + 2);
        else if (!std::strncmp(argv[i], "R=", 2)) {
            std::vector<int> v;
            for (const char* c = argv[i] + 2; *c;) {
                v.push_back(std::atoi(c));
                while (*c && *c != ',') ++c;
                if (*c == ',') ++c;
            }
            v.resize(6, 0);
            runs.push_back(v);
        }
        else {
            std::printf("usage: kern_dsa_tests [check] [speed] [pspeed [T=n] [C=ctx] [Q=noise] [Z=1] [X=ctx_cap] [P=rows "
                        "per launch] [K=8|16] [A=1] [R=T,C,X,P[,S[,A]] ...]] [prof]\n");
            return 1;
        }
    }
    if (!do_check && !do_speed && !do_prof && !do_pspeed) do_check = do_speed = true;

    Dev D;
    D.slots = kSlots;
    D.kv16 = dalloc<uint8_t>((size_t)D.slots * kKvRow16);
    D.kv8 = dalloc<uint8_t>((size_t)D.slots * kKvRow8);
    D.ikc = dalloc<uint8_t>((size_t)D.slots * kIdxRow);
    D.iks = dalloc<float>(D.slots);
    CK(cudaMemset(D.kv16, 0, (size_t)D.slots * kKvRow16));
    CK(cudaMemset(D.kv8, 0, (size_t)D.slots * kKvRow8));
    // k_norm weight and bias in a LayerNorm's usual range
    D.knw_h.resize(128), D.knb_h.resize(128);
    for (int i = 0; i < 128; ++i) {
        D.knw_h[i] = f2bf(0.5f + (float)((i * 37) % 101) / 100.0f);
        D.knb_h[i] = f2bf(0.2f * (float)(((i * 53) % 41) - 20) / 20.0f);
    }
    D.knw = dalloc<uint16_t>(128), D.knb = dalloc<uint16_t>(128);
    CK(cudaMemcpy(D.knw, D.knw_h.data(), 256, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(D.knb, D.knb_h.data(), 256, cudaMemcpyHostToDevice));
    D.inf = dalloc<float>((size_t)kMaxRows * kLdIn);
    D.inh = dalloc<uint16_t>((size_t)kMaxRows * kLdIn);
    D.out = dalloc<float>((size_t)kMaxRows * kQ);
    D.out16 = dalloc<uint16_t>((size_t)kMaxRows * kQ);
    const size_t bp = scratch_bytes(kPromptRows, kPromptCtx), bd = scratch_bytes(kDecRows, kSlots);
    CK(cudaMalloc(&D.scp, bp));
    CK(cudaMalloc(&D.scd, bd));
    CK(cudaMemset(D.scp, 0, bp));
    CK(cudaMemset(D.scd, 0, bd));
    D.sp = carve(D.scp, kPromptRows, kPromptCtx);
    D.sd = carve(D.scd, kDecRows, kSlots);
    std::printf("scratch: prompt %d rows x %d ctx %.1f MB, decode %d rows x %d ctx %.1f MB\n", kPromptRows, kPromptCtx,
                bp / 1e6, kDecRows, kSlots, bd / 1e6);
    CK(cudaHostAlloc(&D.gen, kMaxRows * sizeof(GenRow), cudaHostAllocMapped));
    CK(cudaHostAlloc(&D.rows, kMaxRows * sizeof(Row), cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer((void**)&D.gen_d, D.gen, 0));
    CK(cudaHostGetDevicePointer((void**)&D.rows_d, D.rows, 0));
    CK(cudaStreamCreateWithFlags(&D.s, cudaStreamNonBlocking));

    if (do_check) {
        // index_norm against FP64 (the indexer query's LayerNorm helper)
        std::printf("index_norm\n");
        const int rows = 4;
        std::vector<uint16_t> x((size_t)rows * kHidden), w(kHidden), b(kHidden);
        for (size_t i = 0; i < x.size(); ++i) x[i] = f2bf((float)((long)((i * 7919) % 2003) - 1000) / 300.0f);
        for (int i = 0; i < kHidden; ++i) w[i] = f2bf(0.5f + (i % 97) / 97.0f), b[i] = f2bf(((i % 31) - 15) / 60.0f);
        uint16_t *dx = dalloc<uint16_t>(x.size()), *dw = dalloc<uint16_t>(kHidden), *db = dalloc<uint16_t>(kHidden),
                 *dy = dalloc<uint16_t>(x.size());
        CK(cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dw, w.data(), kHidden * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(db, b.data(), kHidden * 2, cudaMemcpyHostToDevice));
        CK(index_norm(dx, kHidden, dw, db, dy, kHidden, rows, D.s));
        CK(cudaStreamSynchronize(D.s));
        const auto y = down(dy, x.size());
        int off = 0;
        double worst = 0;
        for (int r = 0; r < rows; ++r) {
            double mu = 0, var = 0;
            for (int i = 0; i < kHidden; ++i) mu += bf2f(x[(size_t)r * kHidden + i]);
            mu /= kHidden;
            for (int i = 0; i < kHidden; ++i) var += std::pow(bf2f(x[(size_t)r * kHidden + i]) - mu, 2);
            var /= kHidden;
            for (int i = 0; i < kHidden; ++i) {
                const double ref =
                    (bf2f(x[(size_t)r * kHidden + i]) - mu) / std::sqrt(var + 1e-6) * bf2f(w[i]) + bf2f(b[i]);
                const float gv = bf2f(y[(size_t)r * kHidden + i]);
                off += gv != rbf((float)ref);
                worst = std::max(worst, std::fabs(gv - ref) / std::max(std::fabs(ref), 1e-3));
            }
        }
        check(worst < 8e-3, "index_norm vs FP64: %d of %d values not the nearest bf16 (max %.1e relative)", off,
              rows * kHidden, worst);
        for (void* p : {(void*)dx, (void*)dw, (void*)db, (void*)dy}) CK(cudaFree(p));

        // mma e4m3 with its operands swapped (mma_swap_kernel): codes from a hash, every finite code (NaN codes
        // 0x7F / 0xFF replaced), so the sums span a wide range and round often.
        {
            const int tiles = 8192;
            std::vector<uint32_t> xs((size_t)tiles * 8 * 32), ys((size_t)tiles * 16 * 32);
            auto code_word = [](uint32_t i) {
                uint32_t h = i * 0x9E3779B1u;
                h ^= h >> 15, h *= 0x2C1B3C6Du, h ^= h >> 12, h *= 0x297A2D39u, h ^= h >> 15;
                uint32_t wv = 0;
                for (int b = 0; b < 4; ++b) {
                    uint32_t c = (h >> (8 * b)) & 0xFFu;
                    if ((c & 0x7Fu) == 0x7Fu) c ^= 1u;
                    wv |= c << (8 * b);
                }
                return wv;
            };
            for (size_t i = 0; i < xs.size(); ++i) xs[i] = code_word((uint32_t)i);
            for (size_t i = 0; i < ys.size(); ++i) ys[i] = code_word((uint32_t)(i + 0x40000000u));
            uint32_t *dxs = dalloc<uint32_t>(xs.size()), *dys = dalloc<uint32_t>(ys.size());
            float *dd = dalloc<float>((size_t)tiles * 128), *de = dalloc<float>((size_t)tiles * 128);
            CK(cudaMemcpy(dxs, xs.data(), xs.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dys, ys.data(), ys.size() * 4, cudaMemcpyHostToDevice));
            mma_swap_kernel<<<tiles / 8, 256, 0, D.s>>>(dxs, dys, tiles, dd, de);
            CK(cudaGetLastError());
            CK(cudaStreamSynchronize(D.s));
            const auto hd = down(dd, (size_t)tiles * 128), he = down(de, (size_t)tiles * 128);
            long long diff = 0;
            for (int w = 0; w < tiles; ++w)
                for (int yi = 0; yi < 16; ++yi)
                    for (int xi = 0; xi < 8; ++xi)
                        diff += std::memcmp(&hd[(size_t)w * 128 + yi * 8 + xi], &he[(size_t)w * 128 + xi * 16 + yi], 4) != 0;
            check(diff == 0, "mma e4m3: an entry has the same bits with the operands swapped (decode: keys as A, prompt: "
                             "queries as A): %lld of %d differ", diff, tiles * 128);
            for (void* p : {(void*)dxs, (void*)dys, (void*)dd, (void*)de}) CK(cudaFree(p));
        }
        // The FP8 attend's decode (lever 48: by bits and one bf16 multiply where that is exact) against the cvt path.
        {
            uint32_t* dc = dalloc<uint32_t>(2);
            CK(kv8_decode_check(dc, D.s));
            CK(cudaStreamSynchronize(D.s));
            const auto hc = down(dc, 2);
            check(hc[0] == 0 && hc[1] == 64516u * 125u,
                  "fp8 KV decode: every e4m3 pair at scales 2^-140..2^20 == the cvt path (%u of %u registers differ; "
                  "%u cases on the fast path)", hc[0], 65536u * 161u * 8u, hc[1]);
            CK(cudaFree(dc));
        }
        checks(D);
    }
    if (do_speed) speed(D);
    if (do_pspeed && runs.empty()) pspeed(D, pspeed_t, pspeed_ctx, qnoise, qmode, po);
    for (const auto& v : runs) {
        POpt o = po;
        o.cap = v[2], o.piece = v[3], o.pscratch = v[4] != 0, o.att8 = v[5] != 0 || po.att8;
        pspeed(D, v[0], v[1], qnoise, qmode, o);
    }
    if (do_prof) prof(D);
    if (do_check) std::printf("%s: %d checks, %d failed\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
