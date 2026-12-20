// head.cu - output head (spec 07, design A15 stage 1): the lm_head product through prod(), then the selection in
// two PDL kernels: per (row, chunk of 1,940 ids) the max, argmax, sum of exp and a sorted top-k; per row the merge
// of the 128 chunks into argmax, log-sum-exp and the top-k with log-probabilities. All orders are fixed by the id
// layout alone, so a row's results never depend on n or on the other rows.
#include "src/kern/head/head.h"
#include "src/kern/prod/prod_core.cuh"

#include <climits>
#include <cmath>

namespace fp4::kern {
namespace {

constexpr int kThreads = 128;                 // per chunk CTA and per merge CTA (one thread per chunk)
constexpr int kVec = kHeadChunk / 4;          // 485 float4 per chunk
constexpr int kPerThread = 4;                 // float4 per thread (128 * 4 >= 485)
static_assert(kHeadChunk * kHeadChunks == kHeadVocab && kHeadChunk % 4 == 0 && kThreads * kPerThread >= kVec);
static_assert(kHeadChunks == kThreads);

struct Scr {
    float* cmax;   // [32][128]
    int* carg;     // [32][128]
    float* csum;   // [32][128] sum of exp(z - cmax) over the chunk
    float* cv;     // [32][128][kHeadMaxK] the chunk's top-k values, sorted
    int* ci;       // [32][128][kHeadMaxK]
};
constexpr size_t kPer = static_cast<size_t>(kHeadMaxRows) * kHeadChunks;
Scr split(void* base) {
    char* b = static_cast<char*>(base);
    Scr s;
    s.cmax = reinterpret_cast<float*>(b);
    s.carg = reinterpret_cast<int*>(b + kPer * 4);
    s.csum = reinterpret_cast<float*>(b + kPer * 8);
    s.cv = reinterpret_cast<float*>(b + kPer * 12);
    s.ci = reinterpret_cast<int*>(b + kPer * 12 + kPer * kHeadMaxK * 4);
    return s;
}

// (value desc, id asc): the order of design A14 for argmax and sorting.
__device__ __forceinline__ bool better(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }

__device__ __forceinline__ void warp_best(float& v, int& i) {
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        const int oi = __shfl_xor_sync(0xffffffffu, i, o);
        if (better(ov, oi, v, i)) v = ov, i = oi;
    }
}

// Block-wide best of (v, i) over the NW warps; every thread gets the result. buf: [NW] pairs for this round.
template <int NW = kThreads / 32>
__device__ __forceinline__ void block_best(float& v, int& i, float* bv, int* bi) {
    warp_best(v, i);
    const int w = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) bv[w] = v, bi[w] = i;
    __syncthreads();
    v = bv[0], i = bi[0];
#pragma unroll
    for (int k = 1; k < NW; ++k)
        if (better(bv[k], bi[k], v, i)) v = bv[k], i = bi[k];
}

// Block sum in a fixed tree: lanes by butterfly (all lanes equal), then ((w0 + w1) + (w2 + w3)).
__device__ __forceinline__ float block_sum(float s, float* buf) {
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) buf[threadIdx.x >> 5] = s;
    __syncthreads();
    return (buf[0] + buf[1]) + (buf[2] + buf[3]);
}

__global__ void __launch_bounds__(kThreads) chunk_kernel(const float* logits, int ldl, const int* n_live, int ncap,
                                                         const int* on, Scr s) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int n = n_live ? min(ncap, *n_live) : ncap;
    const int row = blockIdx.x / kHeadChunks, c = blockIdx.x % kHeadChunks, t = threadIdx.x;
    if (row >= n || (on && !on[row])) return;
    __shared__ float sbv[2][4], ssum[4];
    __shared__ int sbi[2][4];
    const float4* p = reinterpret_cast<const float4*>(logits + static_cast<size_t>(row) * ldl + c * kHeadChunk);
    const int base = c * kHeadChunk;
    float v[4 * kPerThread];
    // value j = 4 q + e has id base + 4 (t + 128 q) + e: ascending in j, so a strict > keeps the lowest id
#pragma unroll
    for (int q = 0; q < kPerThread; ++q) {
        const int i4 = t + kThreads * q;
        const float4 a = i4 < kVec ? p[i4] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        v[4 * q] = a.x, v[4 * q + 1] = a.y, v[4 * q + 2] = a.z, v[4 * q + 3] = a.w;
    }
    auto id_of = [&](int j) { return base + 4 * (t + kThreads * (j >> 2)) + (j & 3); };
    auto valid = [&](int j) { return t + kThreads * (j >> 2) < kVec; };
    float bv = -INFINITY;
    int bi = INT_MAX;
#pragma unroll
    for (int j = 0; j < 4 * kPerThread; ++j)
        if (valid(j) && better(v[j], id_of(j), bv, bi)) bv = v[j], bi = id_of(j);
    block_best(bv, bi, sbv[0], sbi[0]);
    const float m = bv;
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < 4 * kPerThread; ++j)
        if (valid(j) && v[j] > -INFINITY) sum += expf(v[j] - m);   // -inf adds 0 (also in a chunk of only -inf)
    sum = block_sum(sum, ssum);
    const size_t o = static_cast<size_t>(row) * kHeadChunks + c;
    if (t == 0) s.cmax[o] = m, s.carg[o] = bi, s.csum[o] = sum;
}

constexpr int kCap = 2048;   // candidates sorted by rank in shared memory; more (near-constant rows) take k rounds

// Per row: argmax, max and lse over the chunk statistics (thread c = chunk c), then the top-k by a threshold
// screen: L = the k-th largest chunk maximum bounds the k-th largest logit from below (k chunks hold a value >= L),
// so the top-k lie among the values >= L, all in chunks whose maximum is >= L. Those are gathered (any order) and
// each one's place is its rank in the total order (value desc, id asc), which is unique: the result is the same
// whatever the order of gathering.
constexpr int kSelThreads = 512;   // threads >= 128 join the chunk-statistics trees with neutral values
__global__ void __launch_bounds__(kSelThreads) select_kernel(const int* n_live, int ncap, int k, const int* on, Scr s,
                                                             HeadOut out) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int n = n_live ? min(ncap, *n_live) : ncap;
    const int row = blockIdx.x, c = threadIdx.x;
    if (row >= n || (on && !on[row])) return;
    __shared__ float cm[kHeadChunks];
    __shared__ int qual[kHeadChunks];
    __shared__ float cand_v[kCap];
    __shared__ int cand_i[kCap];
    __shared__ int ncand, nqual;
    __shared__ float sL;
    __shared__ float sbv[2][kSelThreads / 32], ssum[kSelThreads / 32];
    __shared__ int sbi[2][kSelThreads / 32];
    const bool own = c < kHeadChunks;   // thread c < 128 = chunk c; the trees read warps 0..3 only
    const size_t o = static_cast<size_t>(row) * kHeadChunks + (own ? c : 0);
    const float m = own ? s.cmax[o] : -INFINITY, cs = own ? s.csum[o] : 0.f;
    float bv = m;
    int bi = own ? s.carg[o] : INT_MAX;
    block_best(bv, bi, sbv[0], sbi[0]);
    const float M = bv;
    const float lse = M + logf(block_sum(own ? cs * expf(m - M) : 0.f, ssum));
    if (c == 0) out.argmax[row] = bi, out.max_logit[row] = M, out.lse[row] = lse;
    if (k == 0) return;

    if (own) cm[c] = m;
    if (c == 0) ncand = 0, nqual = 0;
    __syncthreads();
    if (own) {
        int gt = 0, ge = 0;
        for (int j = 0; j < kHeadChunks; ++j) gt += cm[j] > m, ge += cm[j] >= m;
        if (gt < k && k <= ge) sL = m;   // every thread that writes writes the same value
    }
    __syncthreads();
    const float L = sL;
    if (own && m >= L) qual[atomicAdd(&nqual, 1)] = c;   // chunks holding a value >= L, any order
    __syncthreads();
    const float* lrow = out.logits + static_cast<size_t>(row) * out.ldl;
    const int nq = nqual, items = nq * kVec;
    constexpr int U = 4;   // loads in flight per thread
    for (int i0 = c; i0 < items; i0 += U * kSelThreads) {
        float4 a[U];
        int id0[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int i = i0 + u * kSelThreads;
            if (i < items) {
                const int qc = i / kVec, i4 = i - qc * kVec, ch = qual[qc];
                id0[u] = ch * kHeadChunk + 4 * i4;
                a[u] = *reinterpret_cast<const float4*>(lrow + id0[u]);
            } else {
                id0[u] = 0, a[u] = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const float v[4] = {a[u].x, a[u].y, a[u].z, a[u].w};
#pragma unroll
            for (int e = 0; e < 4; ++e)
                if (v[e] >= L) {
                    const int slot = atomicAdd(&ncand, 1);
                    if (slot < kCap) cand_v[slot] = v[e], cand_i[slot] = id0[u] + e;
                }
        }
    }
    __syncthreads();
    const int cnt = ncand;
    if (cnt <= kCap) {
        for (int i = c; i < cnt; i += kSelThreads) {
            const float v = cand_v[i];
            const int id = cand_i[i];
            int rank = 0;
            for (int j = 0; j < cnt; ++j) rank += better(cand_v[j], cand_i[j], v, id);
            if (rank < k) {
                const size_t q = static_cast<size_t>(row) * k + rank;
                out.top_id[q] = id, out.top_logit[q] = v, out.top_logprob[q] = v - lse;
            }
        }
        return;
    }
    // Too many values >= L (near-constant rows): k rounds of the block best after the previous winner.
    float pv = INFINITY;
    int pi = -1;
    for (int r = 0; r < k; ++r) {
        float rv = -INFINITY;
        int ri = INT_MAX;
        for (int qc = 0; qc < nq; ++qc) {
            const int ch = qual[qc];
            const float* p = lrow + ch * kHeadChunk;
            for (int j = c; j < kHeadChunk; j += kSelThreads) {
                const float v = p[j];
                const int id = ch * kHeadChunk + j;
                if (v >= L && better(pv, pi, v, id) && better(v, id, rv, ri)) rv = v, ri = id;
            }
        }
        block_best<kSelThreads / 32>(rv, ri, sbv[(r + 1) & 1], sbi[(r + 1) & 1]);
        if (c == 0) {
            const size_t q = static_cast<size_t>(row) * k + r;
            out.top_id[q] = ri, out.top_logit[q] = rv, out.top_logprob[q] = rv - lse;
        }
        pv = rv, pi = ri;
    }
}

}  // namespace

size_t head_scratch_bytes() { return kPer * 12 + kPer * kHeadMaxK * 8; }

ProdMatrix head_matrix(const void* lm_head) {
    ProdMatrix m;
    m.fmt = WFmt::bf16, m.M = kHeadVocab, m.K = kHeadHidden, m.w = lm_head;
    m.chains = prod_chains(WFmt::bf16, kHeadVocab, kHeadHidden);
    return m;
}

cudaError_t head_select(int ncap, const int* n_live, int k, const HeadOut& out, void* scratch, cudaStream_t st, bool pdl) {
    return head_select_rows(ncap, n_live, nullptr, k, out, scratch, st, pdl);
}

cudaError_t head_select_rows(int ncap, const int* n_live, const int* on, int k, const HeadOut& out, void* scratch,
                             cudaStream_t st, bool pdl) {
    if (ncap < 1 || ncap > kHeadMaxRows || k < 0 || k > kHeadMaxK || !out.logits || out.ldl < kHeadVocab || out.ldl % 4 ||
        !out.argmax || !out.max_logit || !out.lse || (k > 0 && (!out.top_id || !out.top_logit || !out.top_logprob)) || !scratch)
        return cudaErrorInvalidValue;
    const Scr s = split(scratch);
    cudaError_t e = prodcore::launch(chunk_kernel, kHeadChunks * ncap, kThreads, 0, st, pdl,
                                     static_cast<const float*>(out.logits), out.ldl, n_live, ncap, on, s);
    if (e != cudaSuccess) return e;
    return prodcore::launch(select_kernel, ncap, kSelThreads, 0, st, pdl, n_live, ncap, k, on, s, out);
}

cudaError_t head(const void* lm_head, XFmt xf, const void* h, int ldh, int ncap, const int* n_live, int k,
                 const HeadOut& out, void* scratch, cudaStream_t st, bool pdl) {
    if (!lm_head || !h || !out.logits) return cudaErrorInvalidValue;
    const cudaError_t e = prod(head_matrix(lm_head), xf, h, ldh, out.logits, out.ldl, ncap, n_live, st, pdl);
    if (e != cudaSuccess) return e;
    return head_select(ncap, n_live, k, out, scratch, st, pdl);
}

}  // namespace fp4::kern
