// l2req.cu - what a request for data that already lies in L2 costs one SM, by size and by mechanism: cp.async of 8
// and 16 bytes, register loads of 16 and 32 bytes, bulk (TMA) copies of 96 B .. 32 KB, and the same for stores.
// The hc chunk kernels stage their rows per tile in thousands of 8- and 16-byte requests; this says whether the
// count or the bytes bound them. 48 CTAs (one per SM) of 384 threads, each on its own 128 KB of an L2-resident buffer.
#include "lab/common/lab.h"
#include "src/kern/hc/device.cuh"

using namespace fp4::kdev;

constexpr int kThreads = 384, kRound = 32768, kRounds = 4, kSlice = kRound * kRounds;
constexpr int kSmem = 80 * 1024;   // more than half of the SM's shared memory: one CTA per SM

__device__ __forceinline__ void cp8(void* smem, const void* g) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"((uint32_t)__cvta_generic_to_shared(smem)), "l"(g) : "memory");
}
__device__ __forceinline__ void tma_store(void* g, const void* smem, uint32_t bytes) {
    asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(g), "r"(smem_addr(smem)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tma_store_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
__device__ __forceinline__ void tma_store_wait() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }

enum V : int { kCp16, kCp8, kLd16, kLd32, kTma96, kTma512, kTma4k, kTma32k, kSt8, kSt16, kSt32, kTmaSt96, kTmaSt4k, kTmaBoth, kLdSt, kCount };
const char* kNames[kCount] = {"load cp.async 16 B",  "load cp.async 8 B",   "load ld.cg 16 B (regs)", "load ld.cg 32 B (regs)",
                              "load TMA 96 B",       "load TMA 512 B",      "load TMA 4 KB",          "load TMA 32 KB",
                              "store st 8 B",        "store st 16 B",       "store st 32 B",          "store TMA 96 B",
                              "store TMA 4 KB",      "TMA load + TMA store 4 KB", "ld 32 B + st 32 B"};
const int kReq[kCount] = {kRound / 16, kRound / 8, kRound / 16, kRound / 32, kRound / 96, kRound / 512, kRound / 4096, 1,
                          kRound / 8,  kRound / 16, kRound / 32, kRound / 96, kRound / 4096, 2 * kRound / 4096, 2 * kRound / 32};
const int kPiece[kCount] = {16, 8, 16, 32, 96, 512, 4096, 32768, 8, 16, 32, 96, 4096, 4096, 32};

template <int W>
__global__ void __launch_bounds__(kThreads, 1) req_kernel(const uint8_t* src, uint8_t* dst, int reps, unsigned* out) {
    extern __shared__ __align__(128) uint8_t sm[];
    __shared__ uint64_t bar;
    const int tid = threadIdx.x;
    const uint8_t* s0 = src + (size_t)blockIdx.x * kSlice;
    uint8_t* d0 = dst + (size_t)blockIdx.x * kSlice;
    if (tid == 0) mbar_init(&bar, 1);
    __syncthreads();
    unsigned acc = 0, phase = 0;
    for (int rep = 0; rep < reps; ++rep)
        for (int r = 0; r < kRounds; ++r) {
            const uint8_t* s = s0 + r * kRound;
            uint8_t* d = d0 + r * kRound;
            if (W == kCp16) {
                for (int e = tid; e < kRound / 16; e += kThreads) cp_async16(sm + 16 * e, s + 16 * e);
                cp_async_commit();
                cp_async_wait_all();
                __syncthreads();
            } else if (W == kCp8) {
                for (int e = tid; e < kRound / 8; e += kThreads) cp8(sm + 8 * e, s + 8 * e);
                cp_async_commit();
                cp_async_wait_all();
                __syncthreads();
            } else if (W == kLd16) {
                for (int e = tid; e < kRound / 16; e += kThreads) {
                    uint4 v;
                    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(s + 16 * e));
                    acc ^= v.x ^ v.w;
                }
                __syncthreads();
            } else if (W == kLd32) {
                for (int e = tid; e < kRound / 32; e += kThreads) {
                    float v[8];
                    asm volatile("ld.global.cg.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                                 : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7])
                                 : "l"(s + 32 * e));
                    acc ^= __float_as_uint(v[0]) ^ __float_as_uint(v[7]);
                }
                __syncthreads();
            } else if (W == kTma96 || W == kTma512 || W == kTma4k || W == kTma32k) {
                const int pb = W == kTma96 ? 96 : W == kTma512 ? 512 : W == kTma4k ? 4096 : 32768, n = kRound / pb;
                if (tid == 0) mbar_expect_tx(&bar, (uint32_t)(n * pb));
                for (int e = tid; e < n; e += kThreads) tma_load(sm + pb * e, s + pb * e, pb, &bar);
                mbar_wait(&bar, phase & 1);
                ++phase;
                __syncthreads();
            } else if (W == kSt8) {
                for (int e = tid; e < kRound / 8; e += kThreads)
                    asm volatile("st.global.v2.b32 [%0], {%1,%2};" ::"l"(d + 8 * e), "r"(acc), "r"((unsigned)e) : "memory");
                __syncthreads();
            } else if (W == kSt16) {
                for (int e = tid; e < kRound / 16; e += kThreads)
                    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" ::"l"(d + 16 * e), "r"(acc), "r"((unsigned)e), "r"(acc), "r"((unsigned)e)
                                 : "memory");
                __syncthreads();
            } else if (W == kSt32) {
                const float f = (float)tid;
                for (int e = tid; e < kRound / 32; e += kThreads)
                    asm volatile("st.global.v8.f32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"l"(d + 32 * e), "f"(f), "f"(f), "f"(f), "f"(f),
                                 "f"(f), "f"(f), "f"(f), "f"(f)
                                 : "memory");
                __syncthreads();
            } else if (W == kTmaBoth) {   // 32 KB in (into the stage's upper half) and 32 KB out (from its lower half) at once
                const int pb = 4096, n = kRound / pb;
                if (tid == 0) mbar_expect_tx(&bar, (uint32_t)(n * pb));
                for (int e = tid; e < n; e += kThreads) {
                    tma_load(sm + kRound + pb * e, s + pb * e, pb, &bar);
                    tma_store(d + pb * e, sm + pb * e, pb);
                }
                tma_store_commit();
                tma_store_wait();
                mbar_wait(&bar, phase & 1);
                ++phase;
                __syncthreads();
            } else if (W == kLdSt) {   // one 32-byte load and one 32-byte store per thread and step
                for (int e = tid; e < kRound / 32; e += kThreads) {
                    float v[8];
                    asm volatile("ld.global.cg.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                                 : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7])
                                 : "l"(s + 32 * e));
                    asm volatile("st.global.v8.f32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"l"(d + 32 * e), "f"(v[0]), "f"(v[1]), "f"(v[2]),
                                 "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7])
                                 : "memory");
                }
                __syncthreads();
            } else {
                const int pb = W == kTmaSt96 ? 96 : 4096, n = kRound / pb;
                for (int e = tid; e < n; e += kThreads) tma_store(d + pb * e, sm + pb * e, pb);
                tma_store_commit();
                tma_store_wait();
                __syncthreads();
            }
        }
    if ((W <= kTma32k || W == kTmaBoth) && W != kLd16 && W != kLd32) acc ^= *reinterpret_cast<const unsigned*>(sm + 4 * (tid & 1023));
    if (acc == 0x9E3779B9u) out[0] = acc;
}

template <int W>
void run(const uint8_t* src, uint8_t* dst, unsigned* out, int sms) {
    CK(cudaFuncSetAttribute(req_kernel<W>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    const int reps = 100;
    lab::Timing t = lab::time_gpu([&] { req_kernel<W><<<sms, kThreads, kSmem>>>(src, dst, reps, out); }, 7);
    const double rounds = (double)reps * kRounds, us = t.best_ms * 1e3 / rounds;   // per round and CTA
    const double bytes = (double)kReq[W] * kPiece[W];
    std::printf("RESULT %-24s | %5d req x %5d B per round | %7.3f us per round | %6.2f M req/s per SM | %6.1f GB/s per SM | %7.0f GB/s all\n",
                kNames[W], kReq[W], kPiece[W], us, kReq[W] / us, bytes / us / 1e3, bytes / us / 1e3 * sms);
    std::fflush(stdout);
}

int main(int argc, char** argv) {
    int sms = 0;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    if (argc > 1) sms = std::max(1, std::min(sms, std::atoi(argv[1])));   // l2req <CTAs>: fewer SMs at work
    uint8_t *src, *dst;
    unsigned* out;
    const size_t n = (size_t)sms * kSlice;   // 6.3 MB each: both stay in the 24 MiB L2
    CK(cudaMalloc(&src, n));
    CK(cudaMalloc(&dst, n));
    CK(cudaMalloc(&out, 64));
    CK(cudaMemset(src, 1, n));
    CK(cudaMemset(dst, 0, n));
    std::printf("l2req: %d CTAs (one per SM) x %d threads, %d B per round, buffers of %.1f MB (L2-resident)\n", sms, kThreads, kRound,
                n / 1e6);
    run<kCp16>(src, dst, out, sms);
    run<kCp8>(src, dst, out, sms);
    run<kLd16>(src, dst, out, sms);
    run<kLd32>(src, dst, out, sms);
    run<kTma96>(src, dst, out, sms);
    run<kTma512>(src, dst, out, sms);
    run<kTma4k>(src, dst, out, sms);
    run<kTma32k>(src, dst, out, sms);
    run<kSt8>(src, dst, out, sms);
    run<kSt16>(src, dst, out, sms);
    run<kSt32>(src, dst, out, sms);
    run<kTmaSt96>(src, dst, out, sms);
    run<kTmaSt4k>(src, dst, out, sms);
    run<kTmaBoth>(src, dst, out, sms);
    run<kLdSt>(src, dst, out, sms);
    CK(cudaDeviceSynchronize());
    return 0;
}
