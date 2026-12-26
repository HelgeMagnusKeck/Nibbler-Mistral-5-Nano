// expert_cache.cu - the look and the copy of the expert cache (expert_cache.h, lever 60).
#include <algorithm>

#include "src/nano/expert_cache.h"
#include "src/nano/pdl.cuh"

namespace fp4::nano::k {

namespace {

constexpr int kSMs = 48;
constexpr int kLook = kExperts;          // threads of the look: thread e = expert e of the layer
constexpr int kAges = 512;               // classes of age the victims are found by
constexpr int kMaxPlaces = 16384;        // more than the trunk's 14,336 experts
constexpr int kCopyThreads = 256, kCopyPiece = kCopyThreads * 64;   // bytes a CTA copies at a time
constexpr uint32_t kStart = 1u << 20;    // the clock after reset(): no use lies near kExpertCacheLow
constexpr float kHalf = 16.0f * 28;      // looks until a use weighs half: 16 steps of the model's 28 layers
constexpr uint32_t kLead = 4200;         // looks a stamp can lie ahead of the clock: an expert used at every look, 448 log2(448 / ln 2)
static_assert(kExpertCodes % kCopyPiece == 0 && kLook == kAges);

size_t a256(size_t v) { return (v + 255) & ~size_t{255}; }

// One more use at `now`: the weights 2^(-age / kHalf) of the uses before and this one's 1, as one stamp.
__device__ __forceinline__ uint32_t used_now(uint32_t now, uint32_t stamp) {
    const float ahead = (static_cast<float>(kLead) - static_cast<float>(now + kLead - stamp)) / kHalf;
    return now + static_cast<uint32_t>(kHalf * log2f(1.0f + exp2f(ahead)) + 0.5f);
}

// The class of a stamp by its distance from the furthest one possible: 32 looks (about a pass over the 28 layers) each
// for 256 classes, then 256 looks each. The last class: empty places and experts marked as the first to go.
__device__ __forceinline__ int age_class(const ExpertCache& c, uint32_t now, int place) {
    const int x = c.owner[place];
    const uint32_t stamp = x < 0 ? kExpertCacheLow : c.stamp[x];
    if (stamp == kExpertCacheLow) return kAges - 1;
    const uint32_t a = now + kLead - stamp;
    if (a < 256u * 32u) return static_cast<int>(a >> 5);
    return 256 + static_cast<int>(min((a - 256u * 32u) >> 8, static_cast<uint32_t>(kAges - 256 - 2)));
}

// One CTA. The layer's experts in use are the grouping's tiles with n0 == 0. The missing ones take the places of the
// oldest stamps (by class: inside a class any), never one an expert of this look sits in.
// No __restrict__ or __ldg here and in copy_kernel: with either the compiler may move a load of what the kernel in front
// writes before pdl_begin()'s wait.
__global__ void __launch_bounds__(kLook) look_kernel(ExpertCache c, const ExpertTile* qt, const int* nq, int first, bool prompt) {
    pdl_begin();
    __shared__ uint8_t want[kExperts];
    __shared__ uint32_t busy[kMaxPlaces / 32];
    __shared__ int hist[kAges], sum[kAges];
    __shared__ int16_t victim[kExperts];
    __shared__ int nmiss, nhit, nvict, tie, cut, cut_left;
    const int e = threadIdx.x, x = first + e;
    const uint32_t now = c.state->now + 1;
    want[e] = 0, busy[e] = 0, hist[e] = 0;
    if (e == 0) nmiss = nhit = nvict = tie = 0, cut = kAges, cut_left = 0;
    __syncthreads();
    const int Q = *nq;
    for (int q = e; q < Q; q += kLook) {
        const ExpertTile t = qt[q];
        if (t.n0 == 0) want[t.e] = 1;
    }
    __syncthreads();
    const uint8_t* const home = c.home[x];
    const bool in_use = want[e] && home != nullptr;
    const int at = in_use ? c.place[x] : -1;
    int m = -1;   // this expert's number among the missing
    if (in_use && at >= 0) {
        atomicOr(&busy[at >> 5], 1u << (at & 31));
        atomicAdd(&nhit, 1);
    } else if (in_use) {
        m = atomicAdd(&nmiss, 1);
    }
    if (in_use && !prompt) c.stamp[x] = used_now(now, c.stamp[x]);
    __syncthreads();
    const int M = nmiss;
    if (M > 0) {
        for (int p = e; p < c.places; p += kLook)
            if (!((busy[p >> 5] >> (p & 31)) & 1u)) atomicAdd(&hist[age_class(c, now, p)], 1);
        __syncthreads();
        // sum[a] = places of class a and older; the youngest class that is needed is the last a with sum[a + 1] < M
        const int a = kAges - 1 - e;   // thread e: the e-th oldest class
        sum[e] = hist[a];
        __syncthreads();
        for (int o = 1; o < kAges; o <<= 1) {
            const int v = e >= o ? sum[e - o] : 0;
            __syncthreads();
            sum[e] += v;
            __syncthreads();
        }
        const int upto = sum[e], before = e ? sum[e - 1] : 0;
        if (before < M && upto >= M) cut = a, cut_left = M - before;   // one thread at most
        else if (e == kAges - 1 && upto < M) cut = -1;                 // fewer places than missing experts: all of them
        __syncthreads();
        for (int p = e; p < c.places; p += kLook) {
            if ((busy[p >> 5] >> (p & 31)) & 1u) continue;
            const int k = age_class(c, now, p);
            if (k > cut || (k == cut && atomicAdd(&tie, 1) < cut_left)) victim[atomicAdd(&nvict, 1)] = static_cast<int16_t>(p);
        }
        __syncthreads();
        if (m >= 0 && m < nvict) {
            const int p = victim[m], old = c.owner[p];
            if (old >= 0) c.ctab[old] = c.home[old], c.place[old] = -1;
            uint8_t* const dst = c.mem + static_cast<size_t>(p) * kExpertCodes;
            c.owner[p] = x, c.place[x] = p;
            if (prompt) c.stamp[x] = kExpertCacheLow;
            c.ctab[x] = dst;
            c.list[m] = ExpertFetch{home, dst};
        }
        __syncthreads();
    }
    if (e == 0) {
        const int got = min(M, nvict), kind = prompt ? 1 : 0;
        ExpertCacheState& st = *c.state;
        st.now = now, st.n = got;
        st.c.used[kind] += static_cast<unsigned long long>(nhit + M);
        st.c.brought[kind] += static_cast<unsigned long long>(got);
        st.c.in_place[kind] += static_cast<unsigned long long>(M - got);
    }
}

// The list's codes, host to card: every CTA strides over pieces of 16 KB, a thread 64 bytes of each.
__global__ void __launch_bounds__(kCopyThreads) copy_kernel(const ExpertFetch* list, const int* count) {
    pdl_begin();
    constexpr int kPieces = static_cast<int>(kExpertCodes / kCopyPiece);
    const int n = *count * kPieces, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    for (int i = blockIdx.x; i < n; i += gridDim.x) {
        const ExpertFetch f = list[i / kPieces];
        const size_t at = static_cast<size_t>(i % kPieces) * kCopyPiece + static_cast<size_t>(w) * 2048 + static_cast<size_t>(lane) * 16;
        const uint4* s = reinterpret_cast<const uint4*>(f.src + at);
        uint4* d = reinterpret_cast<uint4*>(f.dst + at);
        const uint4 v0 = s[0], v1 = s[32], v2 = s[64], v3 = s[96];
        d[0] = v0, d[32] = v1, d[64] = v2, d[96] = v3;
    }
}

__global__ void reset_kernel(ExpertCache c, const uint8_t* lo, size_t bytes) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < c.experts) {
        const uint8_t* p = c.ctab[i];
        const_cast<const uint8_t**>(c.home)[i] = static_cast<size_t>(p - lo) < bytes ? p : nullptr;
        c.place[i] = -1, c.stamp[i] = kExpertCacheLow;
    }
    if (i < c.places) c.owner[i] = -1;
    if (i == 0) *c.state = ExpertCacheState{}, c.state->now = kStart;
}

}  // namespace

size_t expert_cache_table_bytes(int experts, int places) {
    const size_t E = static_cast<size_t>(experts), P = static_cast<size_t>(places);
    return a256(E * 8) + a256(E * 4) + a256(P * 4) + a256(E * 4) + a256(kExperts * sizeof(ExpertFetch)) + a256(sizeof(ExpertCacheState));
}

ExpertCache expert_cache_view(void* tables, uint8_t* mem, int experts, int places, uint8_t* const* ctab) {
    const size_t E = static_cast<size_t>(experts), P = static_cast<size_t>(places);
    auto* p = static_cast<uint8_t*>(tables);
    ExpertCache c;
    c.places = places, c.experts = experts;
    c.ctab = const_cast<const uint8_t**>(reinterpret_cast<const uint8_t* const*>(ctab));
    c.home = reinterpret_cast<const uint8_t* const*>(p), p += a256(E * 8);
    c.place = reinterpret_cast<int32_t*>(p), p += a256(E * 4);
    c.owner = reinterpret_cast<int32_t*>(p), p += a256(P * 4);
    c.stamp = reinterpret_cast<uint32_t*>(p), p += a256(E * 4);
    c.list = reinterpret_cast<ExpertFetch*>(p), p += a256(kExperts * sizeof(ExpertFetch));
    c.state = reinterpret_cast<ExpertCacheState*>(p);
    c.mem = mem;
    return c;
}

cudaError_t expert_cache_reset(const ExpertCache& c, const uint8_t* host_lo, size_t host_bytes, cudaStream_t s) {
    if (c.places <= 0 || c.places > kMaxPlaces) return cudaErrorInvalidValue;
    reset_kernel<<<(std::max(c.experts, c.places) + 255) / 256, 256, 0, s>>>(c, host_lo, host_bytes);
    return cudaGetLastError();
}

cudaError_t expert_cache_bring(const ExpertCache& c, const MoeGroup& g, int first, bool prompt, cudaStream_t s) {
    if (c.places <= 0) return cudaSuccess;
    if (const cudaError_t e = go(look_kernel, 1, kLook, 0, s, c, g.qt, g.nq, first, prompt); e != cudaSuccess) return e;
    return go(copy_kernel, 2 * kSMs, kCopyThreads, 0, s, c.list, reinterpret_cast<const int*>(&c.state->n));
}

}  // namespace fp4::nano::k
