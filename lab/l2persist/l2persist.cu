// l2persist.cu - does a persisting L2 window keep a small hot buffer in L2 on this machine (WDDM), while a product's
// weights stream through? A one-CTA kernel shaped like the Nano decode step's stream write + read (independent loads
// of a row, a block sum, then a second dependent load: the norm weights) reads `hot` bytes and times itself with
// %globaltimer. Before each such kernel a streaming kernel reads 48 MB (twice the L2) of a 1 GiB buffer, or, in the
// "under load" rows, one streams 4 GiB on a second stream the whole time (about 16 ms; the small kernels are done
// long before it ends). Forms: plain loads; a persisting access policy window over the hot buffer (stream attribute,
// the limit set); loads with an L2::evict_last policy (createpolicy) with and without the limit; and the window
// inside a captured CUDA graph (does the node keep it?).
// Run: pwsh -File tools\gpu.ps1 build\<name>\bin\l2persist.exe [hot KB, default 24 and 288]
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "lab/common/lab.h"

namespace {

constexpr int kThreads = 256;
constexpr size_t kBig = 1ull << 30;          // streamed buffer
constexpr size_t kChunk = 48ull << 20;       // one streaming launch: twice the L2
constexpr int kIters = 64;

__device__ __forceinline__ uint64_t now_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// The product stand-in: every SM, 16-byte loads that do not allocate in L1 (as kern/prod's weights), XOR kept.
__global__ void stream_kernel(const uint4* __restrict__ p, size_t n, unsigned* out, int reps = 1) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    unsigned acc = 0;
    for (size_t j = blockIdx.x * (size_t)blockDim.x + threadIdx.x; j < n * reps; j += stride) {
        const size_t i = j % n;
        uint4 v;
        asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p + i));
        acc ^= v.x ^ v.w;
    }
    if (acc == 0x9E3779B9u) out[0] = acc;
}

template <bool kHint>
__device__ __forceinline__ float ld_hot(const float* p, uint64_t pol) {
    float v;
    if constexpr (kHint)
        asm volatile("ld.global.L2::cache_hint.f32 %0, [%1], %2;" : "=f"(v) : "l"(p), "l"(pol));
    else
        asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

// The decode step's small kernel in miniature: 3/4 of `hot` as the row (independent loads), a block sum, then the
// last quarter (the weights) scaled by it and summed again; one CTA. t[it] = its time in ns.
template <bool kHint>
__global__ void __launch_bounds__(kThreads) small_kernel(const float* __restrict__ hot, int nfloat, float* __restrict__ out,
                                                         uint64_t* __restrict__ t, int it) {
    __shared__ float red[kThreads / 32];
    const uint64_t t0 = now_ns();
    uint64_t pol = 0;
    if constexpr (kHint) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    const int row = nfloat / 4 * 3;
    float s = 0.f;
    for (int i = threadIdx.x; i < row; i += kThreads) s += ld_hot<kHint>(hot + i, pol);
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    float tot = 0.f;
    for (int w = 0; w < kThreads / 32; ++w) tot += red[w];
    float s2 = 0.f;
    for (int i = row + threadIdx.x; i < nfloat; i += kThreads) s2 += ld_hot<kHint>(hot + i, pol) * tot;
    out[threadIdx.x] = s2;
    __syncthreads();
    if (threadIdx.x == 0) t[it] = now_ns() - t0;
}

double median_us(std::vector<uint64_t> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2] / 1e3;
}

struct Bufs {
    uint4* big;
    float* hot;
    float* out;
    uint64_t* t;
    unsigned* sink;
    int nfloat;
};

// kIters times: stream 48 MB (distinct offsets), then the small kernel. Returns the small kernel's median us.
template <bool kHint>
double quiet(const Bufs& b, cudaStream_t s, int sms) {
    for (int it = 0; it < kIters; ++it) {
        const size_t off = (static_cast<size_t>(it) * kChunk) % (kBig - kChunk);
        stream_kernel<<<sms * 4, 512, 0, s>>>(b.big + off / 16, kChunk / 16, b.sink);
        small_kernel<kHint><<<1, kThreads, 0, s>>>(b.hot, b.nfloat, b.out, b.t, it);
    }
    CK(cudaStreamSynchronize(s));
    std::vector<uint64_t> h(kIters);
    CK(cudaMemcpy(h.data(), b.t, kIters * 8, cudaMemcpyDeviceToHost));
    h.erase(h.begin(), h.begin() + 4);
    return median_us(h);
}

// The small kernel kIters times on s2 while s1 streams 4 GiB (2 CTAs per SM: room for the small one).
template <bool kHint>
double loaded(const Bufs& b, cudaStream_t s1, cudaStream_t s2, int sms) {
    stream_kernel<<<sms * 2, 512, 0, s1>>>(b.big, kBig / 16, b.sink, 4);
    for (int it = 0; it < kIters; ++it) small_kernel<kHint><<<1, kThreads, 0, s2>>>(b.hot, b.nfloat, b.out, b.t, it);
    CK(cudaDeviceSynchronize());
    std::vector<uint64_t> h(kIters);
    CK(cudaMemcpy(h.data(), b.t, kIters * 8, cudaMemcpyDeviceToHost));
    h.erase(h.begin(), h.begin() + 4);
    return median_us(h);
}

void set_window(cudaStream_t s, const void* p, size_t bytes, bool on) {
    cudaStreamAttrValue v{};
    v.accessPolicyWindow.base_ptr = on ? const_cast<void*>(p) : nullptr;
    v.accessPolicyWindow.num_bytes = on ? bytes : 0;
    v.accessPolicyWindow.hitRatio = on ? 1.0f : 0.f;
    v.accessPolicyWindow.hitProp = on ? cudaAccessPropertyPersisting : cudaAccessPropertyNormal;
    v.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    CK(cudaStreamSetAttribute(s, cudaStreamAttributeAccessPolicyWindow, &v));
}

}   // namespace

int main(int argc, char** argv) {
    std::vector<int> kbs;
    for (int i = 1; i < argc; ++i) kbs.push_back(std::atoi(argv[i]));
    if (kbs.empty()) kbs = {24, 288};
    int sms = 0, l2 = 0, pmax = 0, wmax = 0;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    CK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0));
    CK(cudaDeviceGetAttribute(&pmax, cudaDevAttrMaxPersistingL2CacheSize, 0));
    CK(cudaDeviceGetAttribute(&wmax, cudaDevAttrMaxAccessPolicyWindowSize, 0));
    std::printf("L2 %d KiB, persisting at most %d KiB, access window at most %d KiB, %d SMs\n", l2 >> 10, pmax >> 10, wmax >> 10, sms);
    Bufs b{};
    CK(cudaMalloc(&b.big, kBig));
    CK(cudaMemset(b.big, 1, kBig));
    CK(cudaMalloc(&b.out, kThreads * 4));
    CK(cudaMalloc(&b.t, kIters * 8));
    CK(cudaMalloc(&b.sink, 4));
    cudaStream_t s, s2;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
    lab::raw_read(b.big, kBig, b.sink, 5);
    int failed = 0;
    for (int kb : kbs) {
        const size_t hot_bytes = static_cast<size_t>(kb) << 10;
        b.nfloat = static_cast<int>(hot_bytes / 4);
        CK(cudaMalloc(&b.hot, hot_bytes));
        CK(cudaMemset(b.hot, 0, hot_bytes));
        const size_t limit = std::min<size_t>(static_cast<size_t>(pmax), 4u << 20);
        std::printf("hot buffer %d KB (one CTA, %d threads), the small kernel's median time:\n", kb, kThreads);
        // plain
        CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));
        const double a_q = quiet<false>(b, s, sms), a_l = loaded<false>(b, s, s2, sms);
        // persisting window (stream attribute) with the limit set
        CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, limit));
        set_window(s, b.hot, hot_bytes, true);
        set_window(s2, b.hot, hot_bytes, true);
        const double w_q = quiet<false>(b, s, sms), w_l = loaded<false>(b, s, s2, sms);
        set_window(s, b.hot, hot_bytes, false);
        set_window(s2, b.hot, hot_bytes, false);
        CK(cudaCtxResetPersistingL2Cache());
        // evict_last loads, the limit set, then without it
        const double e_q = quiet<true>(b, s, sms), e_l = loaded<true>(b, s, s2, sms);
        CK(cudaCtxResetPersistingL2Cache());
        CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));
        const double z_q = quiet<true>(b, s, sms), z_l = loaded<true>(b, s, s2, sms);
        // the window inside a captured graph
        CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, limit));
        set_window(s, b.hot, hot_bytes, true);
        cudaGraph_t g;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        for (int it = 0; it < kIters; ++it) {
            const size_t off = (static_cast<size_t>(it) * kChunk) % (kBig - kChunk);
            stream_kernel<<<sms * 4, 512, 0, s>>>(b.big + off / 16, kChunk / 16, b.sink);
            small_kernel<false><<<1, kThreads, 0, s>>>(b.hot, b.nfloat, b.out, b.t, it);
        }
        CK(cudaStreamEndCapture(s, &g));
        set_window(s, b.hot, hot_bytes, false);
        size_t nn = 0;
        CK(cudaGraphGetNodes(g, nullptr, &nn));
        std::vector<cudaGraphNode_t> nodes(nn);
        CK(cudaGraphGetNodes(g, nodes.data(), &nn));
        cudaKernelNodeAttrValue nv{};
        CK(cudaGraphKernelNodeGetAttribute(nodes[1], cudaKernelNodeAttributeAccessPolicyWindow, &nv));
        const bool kept = nv.accessPolicyWindow.base_ptr == b.hot && nv.accessPolicyWindow.hitProp == cudaAccessPropertyPersisting;
        CK(cudaGraphInstantiate(&ge, g, 0));
        CK(cudaGraphLaunch(ge, s));
        CK(cudaStreamSynchronize(s));
        CK(cudaGraphLaunch(ge, s));
        CK(cudaStreamSynchronize(s));
        std::vector<uint64_t> h(kIters);
        CK(cudaMemcpy(h.data(), b.t, kIters * 8, cudaMemcpyDeviceToHost));
        h.erase(h.begin(), h.begin() + 4);
        const double g_q = median_us(h);
        CK(cudaGraphExecDestroy(ge));
        CK(cudaGraphDestroy(g));
        CK(cudaCtxResetPersistingL2Cache());
        CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));
        std::printf("RESULT %-44s | after 48 MB streamed %7.2f us | under a 4 GiB stream %7.2f us\n", "plain loads", a_q, a_l);
        std::printf("RESULT %-44s | after 48 MB streamed %7.2f us | under a 4 GiB stream %7.2f us\n", "persisting window, limit set", w_q, w_l);
        std::printf("RESULT %-44s | after 48 MB streamed %7.2f us | under a 4 GiB stream %7.2f us\n", "L2::evict_last loads, limit set", e_q, e_l);
        std::printf("RESULT %-44s | after 48 MB streamed %7.2f us | under a 4 GiB stream %7.2f us\n", "L2::evict_last loads, limit 0", z_q, z_l);
        std::printf("RESULT %-44s | after 48 MB streamed %7.2f us | node keeps the window: %s\n", "persisting window in a captured graph", g_q,
                    kept ? "yes" : "NO");
        if (!kept) failed = 1;
        CK(cudaFree(b.hot));
    }
    return failed;
}
