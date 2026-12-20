// kernels.cu - the engine's own small kernels (see kernels.h): expert re-layout at load, the debug tap, the accept
// step of a round with the device sampler, the state fingerprint of the tests.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>
#include "src/engine/kernels.h"
#include "src/gpu/kernels.cuh"
#include "src/gpu/philox.cuh"
#include "src/kern/draft/draft.h"
#include "src/kern/qsa/qsa.h"
#include "src/load/fragment.h"

namespace fp4::engine {
namespace {

constexpr int kH = 2048, kI = 512;
constexpr size_t kSrcCode = 3ull * kI * kH / 2, kSrcScale = 3ull * kI * kH / 16;      // loader strides
constexpr size_t kGuCode = 2ull * kI * kH / 2, kGuScale = 2ull * kI * kH / 16;         // moe strides
constexpr size_t kDnCode = 1ull * kI * kH / 2, kDnScale = 1ull * kI * kH / 16;

// Fused row rf of the interleaved gate+up matrix comes from stacked row (gate rows 0..511, up rows 512..1023).
__device__ __forceinline__ uint32_t stacked_row(uint32_t rf) {
    const uint32_t i = rf >> 4, j = rf & 15;
    return j < 8 ? 8 * i + j : 512 + 8 * i + (j - 8);
}

// One thread per 4-byte code word of a fused gate+up matrix: 1024 rows x 256 words per expert.
__global__ void gu_codes_kernel(const uint8_t* src, uint8_t* dst, int experts) {
    const size_t t = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    const size_t per = 1024ull * 256;
    if (t >= per * experts) return;
    const uint32_t e = static_cast<uint32_t>(t / per), w = static_cast<uint32_t>(t % per);
    const uint32_t rf = w >> 8, cb = (w & 255) * 4;
    const uint32_t v = *reinterpret_cast<const uint32_t*>(src + e * kSrcCode + load::frag_code_word(stacked_row(rf), cb, kH));
    *reinterpret_cast<uint32_t*>(dst + e * kGuCode + load::frag_code_word(rf, cb, kH)) = v;
}

// One thread per scale byte of a fused gate+up matrix: 1024 rows x 128 blocks per expert.
__global__ void gu_scales_kernel(const uint8_t* src, uint8_t* dst, int experts) {
    const size_t t = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    const size_t per = 1024ull * 128;
    if (t >= per * experts) return;
    const uint32_t e = static_cast<uint32_t>(t / per), w = static_cast<uint32_t>(t % per);
    const uint32_t rf = w >> 7, blk = w & 127;
    dst[e * kGuScale + load::frag_scale_byte(rf, blk, kH)] = src[e * kSrcScale + load::frag_scale_byte(stacked_row(rf), blk, kH)];
}

__global__ void tap_kernel(TapPiece a, TapPiece b, TapPiece c) {
    gpu::pdl_trigger();
    gpu::pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < a.n) a.dst[i] = a.src[i];
    if (i < b.n) b.dst[i] = b.src[i];
    if (i < c.n) c.dst[i] = c.src[i];
}

// No early griddepcontrol.launch_dependents here: kernels after this one read the copied slot tables before their own
// griddepcontrol.wait (gdn scan, "host-written: legal before the wait"). With an early trigger the next kernel, and
// the ones after it (each triggers at its start), could launch before the copy is done and read the previous round's
// table. Without a trigger the next kernel launches only when this one has completed, so every later kernel sees the
// copy. Costs the launch overlap of one tiny kernel per pass.
__global__ void copy_kernel(const int32_t* src, int32_t* dst, int words) {
    gpu::pdl_wait();
    const int end = min(words, (blockIdx.x + 1) * 4096);
    for (int i = blockIdx.x * 4096 + threadIdx.x; i < end; i += blockDim.x)
        dst[i] = reinterpret_cast<const volatile int32_t*>(src)[i];
}

// One CTA per source row, 256 threads x 8 floats. T = float: copied; T = uint16_t: rounded to f16 (RN).
template <class T>
__global__ void __launch_bounds__(256) tap_rows_kernel(const float* src, T* dst, int ldd, const int32_t* nrows,
                                                       int ncap, const int32_t* row_off, int dst_rows) {
    gpu::pdl_trigger();
    gpu::pdl_wait();
    const int r = blockIdx.x;
    if (r >= (nrows ? min(ncap, *nrows) : ncap)) return;
    const int d = r + (row_off ? *row_off : 0);
    if (d < 0 || d >= dst_rows) return;
    const float4* s = reinterpret_cast<const float4*>(src + static_cast<size_t>(r) * 2048) + 2 * threadIdx.x;
    if constexpr (sizeof(T) == 4) {
        float4* o = reinterpret_cast<float4*>(dst + static_cast<size_t>(d) * ldd) + 2 * threadIdx.x;
        o[0] = s[0];
        o[1] = s[1];
    } else {
        const float4 a = s[0], b = s[1];
        auto h2 = [](float lo, float hi) {
            return uint32_t(__half_as_ushort(__float2half_rn(lo))) | uint32_t(__half_as_ushort(__float2half_rn(hi))) << 16;
        };
        *(reinterpret_cast<uint4*>(dst + static_cast<size_t>(d) * ldd) + threadIdx.x) =
            make_uint4(h2(a.x, a.y), h2(a.z, a.w), h2(b.x, b.y), h2(b.z, b.w));
    }
}

// ------------------------------------------------------------------------------------------------ accept

// The distribution of one row: sampler.cpp choose_token step by step (penalties over the row's own history,
// temperature, top-k, top-p, min-p), so it depends only on the row's logits, its history and its position. Returns
// keep >= 1 with the kept candidates in id[0..keep) (value desc, id asc), their weights in pr and *sum their f32 sum in
// that order; 0 for a greedy row, whose token is then *greedy.
// id, z, pr: this row's candidate arrays in shared memory (no stack frame: local memory would be reserved for every
// resident thread of the GPU at module load, tens of MB of the share).
// self >= 0: the token at hist_end is `self`, not hist[hist_end] (a leaf: its position holds its slot's row 1 there).
__device__ int dist(const AcceptSlot& p, int32_t argmax, const int32_t* tid, const float* tz, const int32_t* hist,
                    int32_t hist_end, int32_t self, int32_t* id, float* z, float* pr, float* sum_out, int32_t* greedy) {
    for (int i = 0; i < kAcceptCand; ++i) id[i] = tid[i], z[i] = tz[i];
    const bool penal = p.presence != 0.0f || p.frequency != 0.0f || p.repetition != 1.0f;
    if (penal && p.last_n != 0) {
        const int32_t have = hist_end + 1;
        const int32_t n = p.last_n < 0 ? have : min(have, p.last_n);
        for (int i = 0; i < kAcceptCand; ++i) {
            int cnt = 0;
            for (int32_t q = have - n; q < have; ++q) cnt += (q == hist_end && self >= 0 ? self : hist[q]) == id[i];
            if (!cnt) continue;
            if (p.repetition != 1.0f) z[i] = z[i] > 0 ? __fdiv_rn(z[i], p.repetition) : __fmul_rn(z[i], p.repetition);
            z[i] = __fsub_rn(z[i], __fadd_rn(__fmul_rn(p.frequency, static_cast<float>(cnt)), p.presence));
        }
        for (int i = 1; i < kAcceptCand; ++i) {   // stable insertion sort: value desc, id asc
            const int32_t ci = id[i];
            const float cz = z[i];
            int k = i - 1;
            while (k >= 0 && (z[k] < cz || (z[k] == cz && id[k] > ci))) {
                z[k + 1] = z[k], id[k + 1] = id[k];
                --k;
            }
            z[k + 1] = cz, id[k + 1] = ci;
        }
    }
    if (p.temperature <= 0.0f) {
        *greedy = penal ? id[0] : argmax;
        return 0;
    }
    const int k = p.top_k <= 0 || p.top_k > kAcceptCand ? kAcceptCand : p.top_k;
    float total = 0.0f;
    for (int i = 0; i < k; ++i) {
        pr[i] = expf(__fdiv_rn(__fsub_rn(z[i], z[0]), p.temperature));
        total = __fadd_rn(total, pr[i]);
    }
    int keep = k;
    if (p.top_p < 1.0f) {
        float cum = 0.0f;
        for (int i = 0; i < k; ++i) {
            cum = __fadd_rn(cum, pr[i]);
            if (cum >= __fmul_rn(p.top_p, total)) {
                keep = i + 1;
                break;
            }
        }
    }
    if (p.min_p > 0.0f)
        for (int i = 1; i < keep; ++i)
            if (pr[i] < __fmul_rn(p.min_p, pr[0])) {
                keep = i;
                break;
            }
    float sum = 0.0f;
    for (int i = 0; i < keep; ++i) sum = __fadd_rn(sum, pr[i]);
    *sum_out = sum;
    return keep;
}

// Inverse CDF over w[0..n) in order: the first i with u01 * total < cum_i.
__device__ int32_t draw(const int32_t* id, const float* w, int n, float total, float u01) {
    const float u = __fmul_rn(u01, total);
    float cum = 0.0f;
    for (int i = 0; i < n; ++i) {
        cum = __fadd_rn(cum, w[i]);
        if (u < cum) return id[i];
    }
    return id[n - 1];
}

// The token of one row by the target's own draw (stream 0, counter (draw_pos, 0, 0, 0)): sample-and-match (A14).
__device__ int32_t choose(const AcceptSlot& p, int32_t argmax, const int32_t* tid, const float* tz, const int32_t* hist,
                          int32_t hist_end, int32_t self, uint32_t draw_pos, int32_t* id, float* z, float* pr) {
    float sum = 0.0f;
    int32_t g = argmax;
    const int keep = dist(p, argmax, tid, tz, hist, hist_end, self, id, z, pr, &sum, &g);
    if (!keep) return g;
    return draw(id, pr, keep, sum, gpu::philox_uniform(draw_pos, 0, 0, p.seed_lo, p.seed_hi));
}

// Speculative sampling for row j (AcceptSlot::spec): the row's distribution p over id[0..keep) (weights pr, sum), the
// draft d with its proposal row (qid, qq: 16 ids and their q). Returns the row's token; *kept = 1 when it is d.
// Reuses z as the residual's weights.
__device__ int32_t spec_row(const AcceptSlot& p, int keep, float sum, int32_t d, const int32_t* qid, const float* qq,
                            uint32_t draw_pos, int32_t* id, float* z, const float* pr, int32_t* kept) {
    float qd = 0.0f, pd = 0.0f;
    for (int c = kern::kDraftCand - 1; c >= 0; --c)
        if (qid[c] == d) qd = qq[c];
    for (int i = 0; i < keep; ++i)
        if (id[i] == d) pd = pr[i];
    const uint32_t anchor = static_cast<uint32_t>(p.pos0);
    // keep d with probability min(1, p(d) / q(d)), p(d) = pd / sum
    if (__fmul_rn(__fmul_rn(gpu::philox_uniform(draw_pos, 1, anchor, p.seed_lo, p.seed_hi), qd), sum) < pd) {
        *kept = 1;
        return d;
    }
    *kept = 0;
    float total = 0.0f;
    for (int i = 0; i < keep; ++i) {
        float qi = 0.0f;
        for (int c = kern::kDraftCand - 1; c >= 0; --c)
            if (qid[c] == id[i]) qi = qq[c];
        z[i] = fmaxf(__fsub_rn(__fdiv_rn(pr[i], sum), qi), 0.0f);
        total = __fadd_rn(total, z[i]);
    }
    if (!(total > 0.0f))   // p <= q everywhere in f32 (p == q): the test above keeps d almost surely; draw from p
        return draw(id, pr, keep, sum, gpu::philox_uniform(draw_pos, 0, 0, p.seed_lo, p.seed_hi));
    return draw(id, z, keep, total, gpu::philox_uniform(draw_pos, 2, anchor, p.seed_lo, p.seed_hi));
}

// One CTA (one warp) per slot of the window: lane l chooses the tokens of rows l, l + 32, .. (a wide copy round has up
// to kAcceptRows rows; every row's draw is keyed by its own position, so which lane takes it changes no bit), lane 0
// walks the rows.
__global__ void __launch_bounds__(32) accept_kernel(AcceptArgs a) {
    gpu::pdl_trigger();
    __shared__ AcceptSlot p;
    __shared__ int32_t t[kAcceptRows];
    __shared__ int32_t go[kAcceptRows];   // row j's token lets the walk go on to row j + 1
    __shared__ int32_t cid[kAcceptRows][kAcceptCand];
    __shared__ float cz[kAcceptRows][kAcceptCand], cpr[kAcceptRows][kAcceptCand];
    gpu::pdl_wait();
    const int lane = threadIdx.x;
    {   // the slot entry from mapped memory into shared memory, one word per lane
        static_assert(sizeof(AcceptSlot) % 4 == 0);
        const uint32_t* src = reinterpret_cast<const uint32_t*>(a.slots + blockIdx.x);
        uint32_t* dst = reinterpret_cast<uint32_t*>(&p);
        for (int i = lane; i < static_cast<int>(sizeof(AcceptSlot) / 4); i += 32) dst[i] = src[i];
    }
    __syncwarp();
    const int nrows = min(p.nrows, kAcceptRows);
    if (nrows <= 0) return;
    AcceptOut& o = a.out[blockIdx.x];
    const int nleaf = p.mode == kAcceptMatch ? p.nleaf : 0, nchain = nrows - nleaf;
    // speculative sampling: sampled chain rows of a match slot whose drafts come from the ring's DraftQ; leaves keep
    // the match rule on row 0's token (a leaf is taken when the rule drew its id, after d_1 was refused)
    const kern::DraftQ* dq = p.spec == kSpecRs && p.mode == kAcceptMatch && p.temperature > 0.0f && a.qtab
                                 ? static_cast<const kern::DraftQ*>(a.qtab) + p.state
                                 : nullptr;
    for (int j = lane; j < nrows; j += 32) {
        const int row = p.row0 + j;
        const bool leaf = j >= nchain;   // a leaf sits at position pos0 + 1, like row 1
        const int pos = leaf ? p.pos0 + 1 : p.pos0 + j;
        const int32_t* hist = a.history + static_cast<size_t>(p.state) * a.ld_history;
        const int32_t* tid = a.top_id + static_cast<size_t>(row) * kAcceptCand;
        const float* tz = a.top_logit + static_cast<size_t>(row) * kAcceptCand;
        const bool has_next = !leaf && j + 1 < nchain;
        const int32_t d = has_next ? a.ids[row + 1] : -1;
        const bool rs = dq && has_next && j < kern::kDraftDrafts && dq->on && dq->pos == p.pos0 && dq->draft[j] == d;
        if (rs) {
            float sum = 0.0f;
            int32_t g = a.argmax[row], kept = 0;
            const int keep = dist(p, a.argmax[row], tid, tz, hist, pos, -1, cid[j], cz[j], cpr[j], &sum, &g);
            t[j] = spec_row(p, keep, sum, d, dq->id[j], dq->q[j], static_cast<uint32_t>(pos + 1), cid[j], cz[j], cpr[j],
                            &kept);
            go[j] = kept;
        } else {
            t[j] = choose(p, a.argmax[row], tid, tz, hist, pos, leaf ? a.ids[row] : -1, static_cast<uint32_t>(pos + 1),
                          cid[j], cz[j], cpr[j]);
            go[j] = has_next && d == t[j];
        }
        o.choice[j] = t[j];
    }
    __syncwarp();
    if (lane != 0) return;
    int keep = 0, emitted = 0, finish = kAcceptGoOn, take = 0;
    if (p.mode == kAcceptAll) {
        keep = nrows;
    } else if (p.mode == kAcceptForced) {
        keep = min(max(p.force_keep, 0), nrows);
    } else {
        // rows in the order they are walked: the chain, or after row 0 the leaf whose token was drawn
        for (int j = 0; j < nchain; ++j) {
            const int jr = j == 1 && take ? nchain + take - 1 : j;
            const int32_t tok = t[jr];
            o.token[emitted++] = tok;
            bool stop = tok == 248046 || tok == 248044;
            for (int i = 0; i < p.n_stop; ++i) stop |= tok == p.stop[i];
            if (stop) {
                finish = kAcceptStop;
                break;
            }
            if (emitted >= p.budget) {
                finish = kAcceptLength;
                break;
            }
            if (take) break;   // a leaf has no children
            if (j + 1 < nchain && go[j]) continue;
            if (j == 0)
                for (int l = 0; l < nleaf && !take; ++l)
                    if (a.ids[p.row0 + nchain + l] == tok) take = l + 1;
            if (!take) break;
        }
        keep = emitted;
    }
    if (take && keep < 2) take = 0;   // cut at row 0 after all (cannot happen: the loop breaks before choosing)
    o.keep = keep, o.emitted = emitted, o.finish = finish, o.take = take;
    a.gdn_keep[static_cast<size_t>(blockIdx.x) * a.gdn_stride] = keep;
    a.qsa_keep[static_cast<size_t>(blockIdx.x) * a.qsa_stride] = keep;
    if (nleaf > 0) {
        const int leaf_row = take ? p.row0 + nchain + take - 1 : -1;
        if (a.gdn_take) a.gdn_take[static_cast<size_t>(blockIdx.x) * a.gdn_stride] = take;
        if (a.qsa_take) a.qsa_take[static_cast<size_t>(blockIdx.x) * a.qsa_stride] = take ? leaf_row + 1 : 0;
        if (a.drow)   // rows not kept must not reach the DFlash ring (row 1 and the leaves share a position)
            for (int r = p.row0; r < p.row0 + nrows; ++r) {
                const bool kept = take ? r == p.row0 || r == leaf_row : r < p.row0 + keep;
                if (!kept) a.drow[2 * r + 1] = 0x7fffffff;
            }
    }
    if (a.ring_end) {   // DFlash 2: only kept rows land in the ring; the next block starts at the new anchor
        a.ring_end[p.state] = p.pos0 + keep;
        int32_t* ds = a.draft_slot + 4 * blockIdx.x;
        ds[0] = p.state;
        ds[1] = take ? t[nchain + take - 1] : keep > 0 ? t[keep - 1] : a.ids[p.row0];
        ds[2] = p.pos0 + keep;
        ds[3] = 0;
    }
    __threadfence_system();
}

// ------------------------------------------------------------------------------------------------ the tree's PLE rings

// CTA (leaf k, piece y): commit = false: piece y < 3 copies the slot's ring row of position pos - 3 (y + 1) to the
// spare ring; commit = true: piece 0 copies the spare ring's row pos into the slot's ring if the leaf was kept.
__global__ void __launch_bounds__(256) leaf_ring_kernel(const LeafRow* leaves, const int32_t* n, float* ring,
                                                        int ring_rows, int width, bool commit, const int32_t* qsa_take,
                                                        int qsa_stride) {
    gpu::pdl_trigger();
    gpu::pdl_wait();
    const int k = blockIdx.x, y = blockIdx.y;
    if (k >= *n) return;
    const LeafRow L = leaves[k];
    int q;
    float *src, *dst;
    const size_t own = static_cast<size_t>(L.state) * ring_rows, sp = static_cast<size_t>(L.spare) * ring_rows;
    if (commit) {
        if (y || qsa_take[static_cast<size_t>(L.owner) * qsa_stride] != L.row + 1) return;
        q = L.pos;
        src = ring + (sp + q % ring_rows) * width, dst = ring + (own + q % ring_rows) * width;
    } else {
        q = L.pos - 3 * (y + 1);
        if (q < 0) return;
        src = ring + (own + q % ring_rows) * width, dst = ring + (sp + q % ring_rows) * width;
    }
    for (int i = threadIdx.x * 4; i < width; i += 256 * 4)
        *reinterpret_cast<float4*>(dst + i) = *reinterpret_cast<const float4*>(src + i);
}

// ------------------------------------------------------------------------------------------------ fingerprint

__device__ __forceinline__ unsigned long long mix64(unsigned long long x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

__global__ void hash_kernel(const uint32_t* p, size_t words, uint64_t salt, unsigned long long* acc) {
    unsigned long long h = 0;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < words;
         i += static_cast<size_t>(gridDim.x) * blockDim.x)
        h += mix64((salt + i) * 0x9E3779B97F4A7C15ull ^ (static_cast<unsigned long long>(p[i]) << 17 | p[i]));
    for (int o = 16; o >= 1; o >>= 1) h += __shfl_xor_sync(0xffffffffu, h, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(acc, h);
}

// One CTA per ring cell: cells whose tag lies in [lo, hi) add their 5 layers' keys and values and the tag.
__global__ void hash_ring_kernel(const uint32_t* kv, const int32_t* tag, int ring, int lo, int hi, unsigned long long* acc) {
    constexpr int kCells = 2064, kCellWords = 256;   // 2 x 2 x 128 BF16 per layer and cell
    const int cell = blockIdx.x;
    const int t = tag[static_cast<size_t>(ring) * kCells + cell];
    if (t < lo || t >= hi) return;
    unsigned long long h = 0;
    for (int i = threadIdx.x; i < 5 * kCellWords; i += blockDim.x) {
        const int l = i / kCellWords, w = i % kCellWords;
        const uint32_t v = kv[((static_cast<size_t>(ring) * 5 + l) * kCells + cell) * kCellWords + w];
        const unsigned long long salt = (static_cast<unsigned long long>(t) << 20) | static_cast<unsigned long long>(i);
        h += mix64(salt * 0x9E3779B97F4A7C15ull ^ (static_cast<unsigned long long>(v) << 17 | v));
    }
    if (threadIdx.x == 0) h += mix64(0xA5A5ull << 40 ^ static_cast<unsigned long long>(t));
    for (int o = 16; o >= 1; o >>= 1) h += __shfl_xor_sync(0xffffffffu, h, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(acc, h);
}

}  // namespace

cudaError_t relayout_experts(uint8_t* codes, uint8_t* scales, int experts, uint8_t* tmp, cudaStream_t s) {
    const size_t code_bytes = kSrcCode * experts, scale_bytes = kSrcScale * experts;
    uint8_t* tc = tmp;
    uint8_t* ts = tmp + code_bytes;
    cudaError_t e;
    if ((e = cudaMemcpyAsync(tc, codes, code_bytes, cudaMemcpyDeviceToDevice, s)) != cudaSuccess) return e;
    if ((e = cudaMemcpyAsync(ts, scales, scale_bytes, cudaMemcpyDeviceToDevice, s)) != cudaSuccess) return e;
    const size_t nc = 1024ull * 256 * experts, ns = 1024ull * 128 * experts;
    gu_codes_kernel<<<static_cast<unsigned>((nc + 255) / 256), 256, 0, s>>>(tc, codes, experts);
    gu_scales_kernel<<<static_cast<unsigned>((ns + 255) / 256), 256, 0, s>>>(ts, scales, experts);
    if ((e = cudaGetLastError()) != cudaSuccess) return e;
    // down matrices keep their fragment order; they only move together behind the gate+up block
    if ((e = cudaMemcpy2DAsync(codes + kGuCode * experts, kDnCode, tc + kGuCode, kSrcCode, kDnCode, experts,
                               cudaMemcpyDeviceToDevice, s)) != cudaSuccess)
        return e;
    return cudaMemcpy2DAsync(scales + kGuScale * experts, kDnScale, ts + kGuScale, kSrcScale, kDnScale, experts,
                             cudaMemcpyDeviceToDevice, s);
}

cudaError_t interleave_shared(uint16_t* gate_up, uint8_t* tmp, cudaStream_t s) {
    constexpr size_t row = kH * 2, half = 512 * row;
    cudaError_t e;
    if ((e = cudaMemcpyAsync(tmp, gate_up, 2 * half, cudaMemcpyDeviceToDevice, s)) != cudaSuccess) return e;
    uint8_t* d = reinterpret_cast<uint8_t*>(gate_up);
    // 64 groups: 8 gate rows, then 8 up rows
    if ((e = cudaMemcpy2DAsync(d, 16 * row, tmp, 8 * row, 8 * row, 64, cudaMemcpyDeviceToDevice, s)) != cudaSuccess) return e;
    return cudaMemcpy2DAsync(d + 8 * row, 16 * row, tmp + half, 8 * row, 8 * row, 64, cudaMemcpyDeviceToDevice, s);
}

cudaError_t tap(TapPiece a, TapPiece b, TapPiece c, cudaStream_t s) {
    int n = a.n > b.n ? a.n : b.n;
    n = n > c.n ? n : c.n;
    return gpu::launch_pdl(tap_kernel, dim3((n + 255) / 256), dim3(256), 0, s, a, b, c);
}

cudaError_t copy_words(const int32_t* src, int32_t* dst, int words, cudaStream_t s) {
    return gpu::launch_pdl(copy_kernel, dim3((words + 4095) / 4096), dim3(256), 0, s, src, dst, words);
}

cudaError_t tap_rows(const float* src, float* dst, int ldd, const int32_t* nrows, int ncap, const int32_t* row_off,
                     int dst_rows, cudaStream_t s) {
    if (ncap < 1 || ldd % 4) return cudaErrorInvalidValue;
    return gpu::launch_pdl(tap_rows_kernel<float>, dim3(ncap), dim3(256), 0, s, src, dst, ldd, nrows, ncap, row_off, dst_rows);
}
cudaError_t tap_rows(const float* src, uint16_t* dst, int ldd, const int32_t* nrows, int ncap, const int32_t* row_off,
                     int dst_rows, cudaStream_t s) {
    if (ncap < 1 || ldd % 8) return cudaErrorInvalidValue;
    return gpu::launch_pdl(tap_rows_kernel<uint16_t>, dim3(ncap), dim3(256), 0, s, src, dst, ldd, nrows, ncap, row_off,
                           dst_rows);
}

namespace {
// snapshot_tail: CTA = layer, thread = index key dimension. Same selection as qsa's commit for a read ending at p, and
// the entries that commit would not touch keep the slot's values, so the snapshot's TAIL is whole.
__global__ void __launch_bounds__(qsa::kIdxDim) snapshot_tail_kernel(const int32_t* snap, const int32_t* pos0p,
                                                                     const int32_t* state, const float* tail,
                                                                     const float* rwin, size_t rwin_stride, float* dst) {
    gpu::pdl_trigger();
    gpu::pdl_wait();
    const int k = *snap;
    if (k <= 0) return;
    const int layer = blockIdx.x, d = threadIdx.x, pos0 = *pos0p, p = pos0 + k;
    const float* t = tail + static_cast<size_t>(*state) * qsa::kTailFloats + static_cast<size_t>(layer) * 4 * qsa::kIdxDim;
    const float* rw = rwin + static_cast<size_t>(layer) * rwin_stride;
    float* o = dst + static_cast<size_t>(layer) * 4 * qsa::kIdxDim;
    for (int e = 0; e < 4; ++e) {
        const int q = (p & ~3) + e;
        o[e * qsa::kIdxDim + d] = q >= pos0 && q < p ? rw[static_cast<size_t>(q - pos0) * qsa::kIdxDim + d]
                                                     : t[e * qsa::kIdxDim + d];
    }
}
}  // namespace

cudaError_t snapshot_tail(const int32_t* snap, const int32_t* pos0, const int32_t* state, const float* tail,
                          const float* rwin, size_t rwin_stride, float* dst, cudaStream_t s) {
    return gpu::launch_pdl(snapshot_tail_kernel, dim3(qsa::kLayers), dim3(qsa::kIdxDim), 0, s, snap, pos0, state, tail,
                           rwin, rwin_stride, dst);
}

namespace {
// hess_accum: one CTA (8 warps) per 128 x 128 tile (ti <= tj) of H; 32 rows of X per step through shared memory
// (rows past the live count as zeros); warp w owns the 64 x 32 piece (w / 4, w % 4) as 4 x 2 wmma accumulators.
constexpr int kHt = 128, kHr = 32, kHld = kHt + 8;
__global__ void __launch_bounds__(256) hess_kernel(const __nv_bfloat16* x, int ld, int K, const int32_t* nrows, int ncap,
                                                   float* H, unsigned long long* count) {
    using namespace nvcuda;
    gpu::pdl_trigger();
    const int T = K / kHt;
    int b = blockIdx.x, ti = 0;
    while (b >= T - ti) b -= T - ti, ++ti;
    const int tj = ti + b, i0 = ti * kHt, j0 = tj * kHt;
    __shared__ __align__(32) __nv_bfloat16 As[kHr][kHld], Bs[kHr][kHld];
    gpu::pdl_wait();
    const int n = nrows ? min(ncap, *nrows) : ncap;
    if (blockIdx.x == 0 && threadIdx.x == 0 && n > 0) atomicAdd(count, static_cast<unsigned long long>(n));
    const int warp = threadIdx.x >> 5, wi = warp >> 2, wj = warp & 3;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4][2];
    for (int a = 0; a < 4; ++a)
        for (int c = 0; c < 2; ++c) wmma::fill_fragment(acc[a][c], 0.f);
    // loads: 32 rows x 128 columns = 512 uint4 per tile; thread t loads uint4 t and t + 256 of each
    for (int r0 = 0; r0 < n; r0 += kHr) {
        for (int q = threadIdx.x; q < kHr * kHt / 8; q += 256) {
            const int r = q / (kHt / 8), c = (q % (kHt / 8)) * 8;
            uint4 va = make_uint4(0, 0, 0, 0), vb = va;
            if (r0 + r < n) {
                const __nv_bfloat16* row = x + static_cast<size_t>(r0 + r) * ld;
                va = *reinterpret_cast<const uint4*>(row + i0 + c);
                vb = *reinterpret_cast<const uint4*>(row + j0 + c);
            }
            *reinterpret_cast<uint4*>(&As[r][c]) = va;
            *reinterpret_cast<uint4*>(&Bs[r][c]) = vb;
        }
        __syncthreads();
        for (int kk = 0; kk < kHr; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::col_major> fa[4];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> fb[2];
            for (int a = 0; a < 4; ++a) wmma::load_matrix_sync(fa[a], &As[kk][wi * 64 + a * 16], kHld);
            for (int c = 0; c < 2; ++c) wmma::load_matrix_sync(fb[c], &Bs[kk][wj * 32 + c * 16], kHld);
            for (int a = 0; a < 4; ++a)
                for (int c = 0; c < 2; ++c) wmma::mma_sync(acc[a][c], fa[a], fb[c], acc[a][c]);
        }
        __syncthreads();
    }
    if (n <= 0) return;
    for (int a = 0; a < 4; ++a)
        for (int c = 0; c < 2; ++c) {
            float* h = H + static_cast<size_t>(i0 + wi * 64 + a * 16) * K + j0 + wj * 32 + c * 16;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> old;
            wmma::load_matrix_sync(old, h, K, wmma::mem_row_major);
            for (int e = 0; e < old.num_elements; ++e) old.x[e] += acc[a][c].x[e];
            wmma::store_matrix_sync(h, old, K, wmma::mem_row_major);
        }
}
}  // namespace

cudaError_t hess_accum(const uint16_t* x, int ld, int K, const int32_t* nrows, int ncap, float* H,
                       unsigned long long* count, cudaStream_t s) {
    if (K % kHt || ld % 8 || ncap < 1) return cudaErrorInvalidValue;
    const int T = K / kHt;
    return gpu::launch_pdl(hess_kernel, dim3(T * (T + 1) / 2), dim3(256), 0, s,
                           reinterpret_cast<const __nv_bfloat16*>(x), ld, K, nrows, ncap, H, count);
}

namespace {
// dump_iq: CTA x takes chunk row x * 64 + the offset to the next position that is a multiple of 64; 128 threads x
// one float4 = the row's 4 x 128 index queries.
__global__ void __launch_bounds__(128) dump_iq_kernel(const float* iq, const int32_t* nrows, int ncap,
                                                      const int32_t* pos0p, float* dst, int dst_rows) {
    gpu::pdl_trigger();
    gpu::pdl_wait();
    const int pos0 = *pos0p, n = min(ncap, *nrows);
    const int r = blockIdx.x * 64 + ((64 - (pos0 & 63)) & 63);
    if (r >= n || (pos0 + r) / 64 >= dst_rows) return;
    const float4 v = reinterpret_cast<const float4*>(iq + static_cast<size_t>(r) * 512)[threadIdx.x];
    reinterpret_cast<float4*>(dst + static_cast<size_t>((pos0 + r) / 64) * 512)[threadIdx.x] = v;
}
}  // namespace

cudaError_t dump_iq(const float* iq, const int32_t* nrows, int ncap, const int32_t* pos0, float* dst, int dst_rows,
                    cudaStream_t s) {
    if (ncap < 1) return cudaErrorInvalidValue;
    return gpu::launch_pdl(dump_iq_kernel, dim3(ncap / 64 + 1), dim3(128), 0, s, iq, nrows, ncap, pos0, dst, dst_rows);
}

cudaError_t hash_ring(const uint16_t* kv, const int32_t* tag, int ring, int lo, int hi, unsigned long long* acc,
                      cudaStream_t s) {
    hash_ring_kernel<<<2064, 256, 0, s>>>(reinterpret_cast<const uint32_t*>(kv), tag, ring, lo, hi, acc);
    return cudaGetLastError();
}

cudaError_t accept(const AcceptArgs& a, cudaStream_t s) {
    return gpu::launch_pdl(accept_kernel, dim3(a.max_slots), dim3(32), 0, s, a);
}

cudaError_t leaf_ring(const LeafRow* leaves, const int32_t* n, int cap, float* ring, int ring_rows, int width,
                      bool commit, const int32_t* qsa_take, int qsa_stride, cudaStream_t s) {
    if (cap < 1 || width % 4) return cudaErrorInvalidValue;
    return gpu::launch_pdl(leaf_ring_kernel, dim3(cap, commit ? 1 : 3), dim3(256), 0, s, leaves, n, ring, ring_rows, width,
                           commit, qsa_take, qsa_stride);
}

cudaError_t hash_add(const void* p, size_t words, uint64_t salt, unsigned long long* acc, cudaStream_t s) {
    if (!words) return cudaSuccess;
    const size_t blocks = (words + 255) / 256;
    hash_kernel<<<static_cast<unsigned>(blocks < 1024 ? blocks : 1024), 256, 0, s>>>(static_cast<const uint32_t*>(p),
                                                                                  words, salt, acc);
    return cudaGetLastError();
}

}  // namespace fp4::engine
