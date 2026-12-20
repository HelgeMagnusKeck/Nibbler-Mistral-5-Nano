// graph.cu - what one decode pass of ~400 small kernels costs in launch overhead, and how to bring it near zero.
// The pass: 400 kernels, each streams its own 1..8 MB weight buffer (1.89 GB in all, far past the L2) and folds
// the result of the kernel before it into its own, so a wrong dependency shows up as a wrong checksum.
// One mode per process run, each well under a minute:
//   lab_graph sweep                   plain launches vs graph, programmatic dependent launch, parallel branches
//   lab_graph params                  changing kernel parameters between runs: node updates vs data in memory
//   lab_graph wait <auto|spin|yield|block> [pdl] [hi]   host wait modes, graph end -> host latency, jitter;
//                                     hi: high process and thread priority
//   lab_graph cond                    a WHILE conditional node that runs the pass N times on the GPU
#include "lab/common/lab.h"

#include <windows.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>
#include <thread>

namespace {

constexpr int kNodes = 400;
constexpr unsigned kChainSeed = 0x12345u;
int g_sms = 0;

double qpc_us() {
    static const double f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return 1e6 / (double)x.QuadPart; }();
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return t.QuadPart * f;
}

__host__ __device__ inline unsigned pattern(uint64_t i) {
    uint64_t x = i * 0x9E3779B97F4A7C15ull;
    return (unsigned)(x >> 32) ^ (unsigned)x;
}
__global__ void fill_kernel(unsigned* w, size_t words) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < words; i += (size_t)gridDim.x * blockDim.x)
        w[i] = pattern(i);
}

__device__ __forceinline__ unsigned long long gtimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// MODE 0: plain. MODE 1: programmatic dependent launch, wait for the previous kernel first (hides only the launch).
// MODE 2: PDL, stream the weights first and wait only before reading the previous kernel's result (overlaps the
// previous kernel's tail with this kernel's reads).
struct StepArgs {
    const uint4* w;
    size_t n;            // uint4 count
    unsigned* acc;       // one word per kernel, zeroed at the start of every pass
    int k, prev;         // own slot, slot of the kernel whose result is folded in (-1: chain start)
    unsigned salt;       // per-step value as a kernel argument
    const unsigned* salts;   // per-step values as data (device buffer or mapped host memory), may be null
    unsigned long long *t0, *t1;   // first block start / last block end, may be null
};

template <int MODE>
__global__ void __launch_bounds__(512) step_kernel(StepArgs a) {
    if constexpr (MODE > 0) asm volatile("griddepcontrol.launch_dependents;");
    if constexpr (MODE == 1) asm volatile("griddepcontrol.wait;" ::: "memory");
    if (a.t0 && threadIdx.x == 0) atomicMin(a.t0 + a.k, gtimer());
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    unsigned x = 0;
    for (; i + 3 * stride < a.n; i += 4 * stride) {
        const uint4 p = __ldcs(a.w + i), q = __ldcs(a.w + i + stride), r = __ldcs(a.w + i + 2 * stride),
                    s = __ldcs(a.w + i + 3 * stride);
        x ^= p.x ^ p.y ^ p.z ^ p.w ^ q.x ^ q.y ^ q.z ^ q.w ^ r.x ^ r.y ^ r.z ^ r.w ^ s.x ^ s.y ^ s.z ^ s.w;
    }
    for (; i < a.n; i += stride) {
        const uint4 p = __ldcs(a.w + i);
        x ^= p.x ^ p.y ^ p.z ^ p.w;
    }
    x = __reduce_xor_sync(0xffffffffu, x);
    __shared__ unsigned part[16];
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned b = 0;
        for (int j = 0; j < (int)(blockDim.x >> 5); ++j) b ^= part[j];
        atomicXor(a.acc + a.k, b);
    }
    if constexpr (MODE == 2) asm volatile("griddepcontrol.wait;" ::: "memory");
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const unsigned prev = a.prev < 0 ? kChainSeed : *(volatile unsigned*)(a.acc + a.prev);
        atomicXor(a.acc + a.k, prev * 0x01000193u + a.salt + (a.salts ? a.salts[a.k] : 0u));
    }
    if (a.t1) {
        __syncthreads();
        if (threadIdx.x == 0) atomicMax(a.t1 + a.k, gtimer());
    }
}
__global__ void empty_kernel() {}
__global__ void empty_pdl_kernel() {
    asm volatile("griddepcontrol.launch_dependents;");
    asm volatile("griddepcontrol.wait;" ::: "memory");
}
// The last node of a pass: tells the host through one word of mapped memory that the pass is done.
__global__ void done_kernel(volatile unsigned* flag, unsigned v) {
    __threadfence_system();
    *flag = v;
}

// ---------------------------------------------------------------- the weights and the CPU reference
struct Pass {
    char* pool = nullptr;
    size_t total = 0;
    std::vector<size_t> off, bytes;
    std::vector<unsigned> xw;   // XOR of every 32-bit word of each buffer, computed by the CPU
    unsigned* acc = nullptr;
    unsigned long long *t0 = nullptr, *t1 = nullptr;
    unsigned* salts_dev = nullptr;
    unsigned* salts_host = nullptr;   // pinned, mapped
    unsigned* salts_mapped = nullptr;
};

Pass make_pass() {
    Pass p;
    for (int k = 0; k < kNodes; ++k) {
        p.off.push_back(p.total);
        p.bytes.push_back((size_t)(1 + k % 8) << 20);
        p.total += p.bytes.back();
    }
    CK(cudaMalloc(&p.pool, p.total));
    fill_kernel<<<g_sms * 16, 512>>>((unsigned*)p.pool, p.total / 4);
    CK(cudaGetLastError());
    CK(cudaMalloc(&p.acc, kNodes * 4));
    CK(cudaMalloc(&p.t0, kNodes * 8));
    CK(cudaMalloc(&p.t1, kNodes * 8));
    CK(cudaMalloc(&p.salts_dev, kNodes * 4));
    CK(cudaHostAlloc(&p.salts_host, kNodes * 4, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer(&p.salts_mapped, p.salts_host, 0));
    std::memset(p.salts_host, 0, kNodes * 4);
    CK(cudaMemset(p.salts_dev, 0, kNodes * 4));
    p.xw.assign(kNodes, 0);
    std::vector<std::thread> th;
    for (int t = 0; t < 16; ++t)
        th.emplace_back([&p, t] {
            for (int k = t; k < kNodes; k += 16) {
                unsigned x = 0;
                const size_t a = p.off[k] / 4, b = a + p.bytes[k] / 4;
                for (size_t i = a; i < b; ++i) x ^= pattern(i);
                p.xw[k] = x;
            }
        });
    for (auto& t : th) t.join();
    CK(cudaDeviceSynchronize());
    return p;
}

// prev[k] for a pass of `chains` parallel chains
int prev_of(int k, int chains) {
    const int len = kNodes / chains;
    return k % len == 0 ? -1 : k - 1;
}
std::vector<unsigned> expected(const Pass& p, int chains, const std::vector<unsigned>& salt_arg, const std::vector<unsigned>& salt_data) {
    std::vector<unsigned> acc(kNodes);
    for (int k = 0; k < kNodes; ++k) {
        const int pv = prev_of(k, chains);
        const unsigned prev = pv < 0 ? kChainSeed : acc[pv];
        acc[k] = p.xw[k] ^ (prev * 0x01000193u + salt_arg[k] + salt_data[k]);
    }
    return acc;
}
bool check(const Pass& p, const char* what, int chains, const std::vector<unsigned>& salt_arg, const std::vector<unsigned>& salt_data) {
    std::vector<unsigned> got(kNodes);
    CK(cudaMemcpy(got.data(), p.acc, kNodes * 4, cudaMemcpyDeviceToHost));
    const auto want = expected(p, chains, salt_arg, salt_data);
    int bad = 0;
    for (int k = 0; k < kNodes; ++k) bad += got[k] != want[k];
    if (bad) std::printf("CHECK FAILED %s: %d of %d checksums wrong\n", what, bad, kNodes);
    return bad == 0;
}

// ---------------------------------------------------------------- enqueueing one pass
struct Variant {
    int mode = 0;          // kernel MODE
    bool pdl = false;      // launch attribute on every kernel after the first of a chain
    int chains = 1;        // parallel branches
    int blocks = 192, threads = 256;
    bool timers = false;
    int salts = 0;         // 0 none, 1 device buffer filled by a copy node from pinned memory, 2 mapped host memory
};

struct Launcher {
    Pass& p;
    std::vector<unsigned> salt_arg = std::vector<unsigned>(kNodes, 0);
    std::vector<StepArgs> args = std::vector<StepArgs>(kNodes);
    std::vector<cudaGraphNode_t> node = std::vector<cudaGraphNode_t>(kNodes, nullptr);
    cudaStream_t side[4] = {};
    cudaEvent_t ev_fork, ev_join[4];
    explicit Launcher(Pass& pp) : p(pp) {
        for (auto& s : side) CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
        for (auto& e : ev_join) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    }
    void launch_one(cudaStream_t s, const Variant& v, int k, bool first_of_chain, bool capturing) {
        StepArgs& a = args[k];
        a = StepArgs{(const uint4*)(p.pool + p.off[k]), p.bytes[k] / 16, p.acc, k, prev_of(k, v.chains), salt_arg[k],
                     v.salts == 1 ? p.salts_dev : v.salts == 2 ? p.salts_mapped : nullptr, v.timers ? p.t0 : nullptr,
                     v.timers ? p.t1 : nullptr};
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(v.blocks);
        cfg.blockDim = dim3(v.threads);
        cfg.stream = s;
        cudaLaunchAttribute at[1];
        at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[0].val.programmaticStreamSerializationAllowed = 1;
        if (v.pdl && !first_of_chain) {
            cfg.attrs = at;
            cfg.numAttrs = 1;
        }
        if (v.mode == 0) CK(cudaLaunchKernelEx(&cfg, step_kernel<0>, a));
        else if (v.mode == 1) CK(cudaLaunchKernelEx(&cfg, step_kernel<1>, a));
        else CK(cudaLaunchKernelEx(&cfg, step_kernel<2>, a));
        if (capturing) {
            cudaStreamCaptureStatus st;
            const cudaGraphNode_t* deps = nullptr;
            size_t nd = 0;
            CK(cudaStreamGetCaptureInfo(s, &st, nullptr, nullptr, &deps, nullptr, &nd));
            node[k] = nd == 1 ? deps[0] : nullptr;
        }
    }
    void enqueue(cudaStream_t s, const Variant& v, bool capturing) {
        CK(cudaMemsetAsync(p.acc, 0, kNodes * 4, s));
        if (v.timers) {
            CK(cudaMemsetAsync(p.t0, 0xFF, kNodes * 8, s));
            CK(cudaMemsetAsync(p.t1, 0, kNodes * 8, s));
        }
        if (v.salts == 1) CK(cudaMemcpyAsync(p.salts_dev, p.salts_host, kNodes * 4, cudaMemcpyHostToDevice, s));
        if (v.chains == 1) {
            for (int k = 0; k < kNodes; ++k) launch_one(s, v, k, k == 0, capturing);
            return;
        }
        CK(cudaEventRecord(ev_fork, s));
        const int len = kNodes / v.chains;
        for (int c = 0; c < v.chains; ++c) {
            CK(cudaStreamWaitEvent(side[c], ev_fork));
            for (int j = 0; j < len; ++j) launch_one(side[c], v, c * len + j, j == 0, capturing);
            CK(cudaEventRecord(ev_join[c], side[c]));
        }
        for (int c = 0; c < v.chains; ++c) CK(cudaStreamWaitEvent(s, ev_join[c]));
    }
    cudaGraphExec_t capture(cudaStream_t s, const Variant& v, cudaGraph_t* keep = nullptr) {
        cudaGraph_t g;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        enqueue(s, v, true);
        CK(cudaStreamEndCapture(s, &g));
        CK(cudaGraphInstantiate(&ge, g, 0));
        CK(cudaGraphUpload(ge, s));
        if (keep) *keep = g;
        else CK(cudaGraphDestroy(g));
        return ge;
    }
};

double ideal_ms(const Pass& p, unsigned* scratch) {
    lab::Timing t = lab::time_gpu([&] { lab::raw_read_kernel<<<g_sms * 16, 512>>>((const uint4*)p.pool, p.total / 16, scratch); }, 10);
    lab::report("raw read of the whole pass (ceiling)", (double)p.total, t);
    return t.best_ms;   // the median of one long kernel swings by 5% between runs; its best is the stable ceiling
}

const std::vector<unsigned> kZeros(kNodes, 0);

// ---------------------------------------------------------------- sweep
int mode_sweep() {
    Pass p = make_pass();
    unsigned* scratch;
    CK(cudaMalloc(&scratch, 64));
    const double ideal = ideal_ms(p, scratch);
    std::printf("pass: %d kernels, %.1f MB, ideal %.3f ms at the best raw read speed\n", kNodes, p.total / 1e6, ideal);
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    Launcher L(p);
    bool ok = true;
    // empty kernels: the pure cost of a node
    for (int pdl = 0; pdl < 2; ++pdl) {
        cudaGraph_t g;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        for (int k = 0; k < kNodes; ++k) {
            cudaLaunchConfig_t cfg{};
            cfg.gridDim = dim3(g_sms);
            cfg.blockDim = dim3(256);
            cfg.stream = s;
            cudaLaunchAttribute at[1];
            at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            at[0].val.programmaticStreamSerializationAllowed = 1;
            if (pdl && k) cfg.attrs = at, cfg.numAttrs = 1;
            if (pdl) CK(cudaLaunchKernelExC(&cfg, (const void*)empty_pdl_kernel, nullptr));
            else CK(cudaLaunchKernelExC(&cfg, (const void*)empty_kernel, nullptr));
        }
        CK(cudaStreamEndCapture(s, &g));
        CK(cudaGraphInstantiate(&ge, g, 0));
        lab::Timing t = lab::time_gpu([&] { CK(cudaGraphLaunch(ge, s)); }, 20, s);
        std::printf("RESULT %-44s | %7.3f ms per pass | %5.2f us per node\n", pdl ? "graph 400 empty kernels, PDL" : "graph 400 empty kernels",
                    t.median_ms, t.median_ms * 1000 / kNodes);
        CK(cudaGraphExecDestroy(ge));
        CK(cudaGraphDestroy(g));
    }
    struct Shape { int b, t; };
    const Shape shapes[] = {{48, 512}, {96, 512}, {144, 512}, {192, 256}, {288, 256}, {192, 512}};
    struct Case { const char* name; bool graph; int mode; bool pdl; int chains; };
    const Case cases[] = {
        {"stream launches", false, 0, false, 1},     {"stream launches, PDL wait-first", false, 1, true, 1},
        {"stream launches, PDL overlap", false, 2, true, 1}, {"graph", true, 0, false, 1},
        {"graph, PDL wait-first", true, 1, true, 1}, {"graph, PDL overlap", true, 2, true, 1},
        {"graph, 4 parallel chains", true, 0, false, 4}, {"graph, 4 parallel chains, PDL overlap", true, 2, true, 4},
    };
    for (const Case& c : cases) {
        double best = 1e9, best_host = 0;
        lab::Timing bt{};
        Shape bs{};
        for (const Shape& sh : shapes) {
            Variant v;
            v.mode = c.mode, v.pdl = c.pdl, v.chains = c.chains, v.blocks = sh.b, v.threads = sh.t;
            double host_us = 0;
            lab::Timing t;
            if (c.graph) {
                cudaGraphExec_t ge = L.capture(s, v);
                std::vector<double> hs;
                t = lab::time_gpu([&] { const double a = qpc_us(); CK(cudaGraphLaunch(ge, s)); hs.push_back(qpc_us() - a); }, 10, s);
                std::sort(hs.begin(), hs.end());
                host_us = hs[hs.size() / 2];
                CK(cudaGraphExecDestroy(ge));
            } else {
                std::vector<double> hs;
                t = lab::time_gpu([&] { const double a = qpc_us(); L.enqueue(s, v, false); hs.push_back(qpc_us() - a); }, 10, s);
                std::sort(hs.begin(), hs.end());
                host_us = hs[hs.size() / 2];
            }
            CK(cudaStreamSynchronize(s));
            char what[96];
            std::snprintf(what, sizeof what, "%s %dx%d", c.name, sh.b, sh.t);
            ok &= check(p, what, c.chains, kZeros, kZeros);
            if (t.median_ms < best) best = t.median_ms, bt = t, bs = sh, best_host = host_us;
        }
        char name[96];
        std::snprintf(name, sizeof name, "%s, %dx%d", c.name, bs.b, bs.t);
        std::printf("RESULT %-44s | %7.3f ms per pass (best %7.3f) | %6.1f GB/s | over ideal %6.2f us per node | host enqueue %8.1f us\n",
                    name, bt.median_ms, bt.best_ms, p.total / bt.median_ms / 1e6, (bt.median_ms - ideal) * 1000 / kNodes, best_host);
    }
    // where the time goes: per-kernel start/end from the GPU's global timer, graph plain vs graph PDL overlap
    for (int m = 0; m < 3; ++m) {
        Variant v;
        v.mode = m, v.pdl = m > 0, v.blocks = 192, v.threads = 256, v.timers = true;
        cudaGraphExec_t ge = L.capture(s, v);
        for (int r = 0; r < 3; ++r) CK(cudaGraphLaunch(ge, s));
        CK(cudaStreamSynchronize(s));
        ok &= check(p, "timed graph", 1, kZeros, kZeros);
        std::vector<unsigned long long> t0(kNodes), t1(kNodes);
        CK(cudaMemcpy(t0.data(), p.t0, kNodes * 8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(t1.data(), p.t1, kNodes * 8, cudaMemcpyDeviceToHost));
        std::vector<double> gap, dur;
        for (int k = 0; k < kNodes; ++k) {
            dur.push_back((t1[k] - t0[k]) / 1e3);
            if (k) gap.push_back(((long long)t0[k] - (long long)t1[k - 1]) / 1e3);
        }
        std::sort(gap.begin(), gap.end());
        std::sort(dur.begin(), dur.end());
        double sg = 0;
        for (double g : gap) sg += g;
        std::printf("RESULT %-44s | span %7.3f ms | kernel median %6.2f us | gap end->next start: median %6.2f us, p10 %6.2f, p90 %6.2f, sum %7.1f us\n",
                    m == 0 ? "timers: graph 192x256" : m == 1 ? "timers: graph PDL wait-first 192x256" : "timers: graph PDL overlap 192x256",
                    (t1[kNodes - 1] - t0[0]) / 1e6, dur[dur.size() / 2], gap[gap.size() / 2], gap[gap.size() / 10],
                    gap[gap.size() * 9 / 10], sg);
        CK(cudaGraphExecDestroy(ge));
    }
    CK(cudaStreamDestroy(s));
    std::printf("sweep check: %s\n", ok ? "all checksums correct" : "WRONG CHECKSUMS");
    return ok ? 0 : 1;
}

// ---------------------------------------------------------------- params
int mode_params() {
    Pass p = make_pass();
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    Launcher L(p);
    bool ok = true;
    uint64_t rng = 99;
    auto next = [&] { rng = rng * 6364136223846793005ull + 1442695040888963407ull; return (unsigned)(rng >> 33); };
    Variant v;
    v.blocks = 192, v.threads = 256;
    cudaGraph_t g;
    cudaGraphExec_t ge = L.capture(s, v, &g);
    for (int k = 0; k < kNodes; ++k)
        if (!L.node[k]) {
            std::printf("no node handle for kernel %d\n", k);
            return 1;
        }
    const int runs = 60;
    for (int api = 0; api < 2; ++api)
        for (int nupd : {0, 1, 10, 100, 400}) {
            if (api == 1 && nupd != 400 && nupd != 1) continue;
            std::vector<double> upd, lau, tot;
            for (int r = 0; r < runs; ++r) {
                for (int k = 0; k < nupd; ++k) L.salt_arg[k] = next();
                const double a = qpc_us();
                for (int k = 0; k < nupd; ++k) {
                    L.args[k].salt = L.salt_arg[k];
                    void* kp[1] = {&L.args[k]};
                    if (api == 0) {
                        cudaKernelNodeParams np{};
                        np.func = (void*)step_kernel<0>;
                        np.gridDim = dim3(v.blocks);
                        np.blockDim = dim3(v.threads);
                        np.kernelParams = kp;
                        CK(cudaGraphExecKernelNodeSetParams(ge, L.node[k], &np));
                    } else {
                        cudaGraphNodeParams np{};
                        np.type = cudaGraphNodeTypeKernel;
                        np.kernel.func = (void*)step_kernel<0>;
                        np.kernel.gridDim = dim3(v.blocks);
                        np.kernel.blockDim = dim3(v.threads);
                        np.kernel.kernelParams = kp;
                        CK(cudaGraphExecNodeSetParams(ge, L.node[k], &np));
                    }
                }
                const double b = qpc_us();
                CK(cudaGraphLaunch(ge, s));
                const double c = qpc_us();
                CK(cudaStreamSynchronize(s));
                upd.push_back(b - a), lau.push_back(c - b), tot.push_back(qpc_us() - a);
            }
            ok &= check(p, "node updates", 1, L.salt_arg, kZeros);
            std::sort(upd.begin(), upd.end());
            std::sort(lau.begin(), lau.end());
            std::sort(tot.begin(), tot.end());
            char name[80];
            std::snprintf(name, sizeof name, "%s, %d nodes updated", api ? "cudaGraphExecNodeSetParams" : "cudaGraphExecKernelNodeSetParams", nupd);
            std::printf("RESULT %-44s | updates %8.1f us (%5.2f us each) | launch call %6.1f us | launch->synced %8.1f us\n", name,
                        upd[runs / 2], nupd ? upd[runs / 2] / nupd : 0.0, lau[runs / 2], tot[runs / 2] - upd[runs / 2]);
        }
    // whole-graph update: capture again with new arguments, then cudaGraphExecUpdate
    {
        std::vector<double> cap, upd;
        for (int r = 0; r < 10; ++r) {
            for (int k = 0; k < kNodes; ++k) L.salt_arg[k] = next();
            const double a = qpc_us();
            cudaGraph_t g2;
            CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            L.enqueue(s, v, false);
            CK(cudaStreamEndCapture(s, &g2));
            const double b = qpc_us();
            cudaGraphExecUpdateResultInfo info{};
            CK(cudaGraphExecUpdate(ge, g2, &info));
            const double c = qpc_us();
            CK(cudaGraphDestroy(g2));
            CK(cudaGraphLaunch(ge, s));
            CK(cudaStreamSynchronize(s));
            cap.push_back(b - a), upd.push_back(c - b);
        }
        ok &= check(p, "cudaGraphExecUpdate", 1, L.salt_arg, kZeros);
        std::sort(cap.begin(), cap.end());
        std::sort(upd.begin(), upd.end());
        std::printf("RESULT %-44s | capture %8.1f us | cudaGraphExecUpdate %8.1f us\n", "re-capture 400 + whole-graph update", cap[5], upd[5]);
        std::fill(L.salt_arg.begin(), L.salt_arg.end(), 0u);
    }
    CK(cudaGraphExecDestroy(ge));
    CK(cudaGraphDestroy(g));
    // per-step values as data: (1) a copy node from pinned memory into a device buffer, (2) kernels read mapped memory
    for (int mode = 1; mode <= 2; ++mode) {
        Variant vd = v;
        vd.salts = mode;
        cudaGraphExec_t gd = L.capture(s, vd);
        std::vector<double> lau, tot;
        lab::Timing gpu{};
        std::vector<unsigned> want(kNodes);
        for (int r = 0; r < runs; ++r) {
            for (int k = 0; k < kNodes; ++k) p.salts_host[k] = want[k] = next();
            const double a = qpc_us();
            CK(cudaGraphLaunch(gd, s));
            const double b = qpc_us();
            CK(cudaStreamSynchronize(s));
            lau.push_back(b - a), tot.push_back(qpc_us() - a);
        }
        ok &= check(p, mode == 1 ? "salts via copy node" : "salts via mapped memory", 1, kZeros, want);
        gpu = lab::time_gpu([&] { CK(cudaGraphLaunch(gd, s)); }, 10, s);
        std::sort(lau.begin(), lau.end());
        std::sort(tot.begin(), tot.end());
        std::printf("RESULT %-44s | launch call %6.1f us | launch->synced %8.1f us | GPU pass %7.3f ms\n",
                    mode == 1 ? "400 values: pinned -> copy node -> device" : "400 values: kernels read mapped memory",
                    lau[runs / 2], tot[runs / 2], gpu.median_ms);
        CK(cudaGraphExecDestroy(gd));
    }
    {
        cudaGraphExec_t g0 = L.capture(s, v);
        lab::Timing gpu = lab::time_gpu([&] { CK(cudaGraphLaunch(g0, s)); }, 10, s);
        std::printf("RESULT %-44s | GPU pass %7.3f ms\n", "no per-step values (reference)", gpu.median_ms);
        CK(cudaGraphExecDestroy(g0));
    }
    CK(cudaStreamDestroy(s));
    std::printf("params check: %s\n", ok ? "all checksums correct" : "WRONG CHECKSUMS");
    return ok ? 0 : 1;
}

// ---------------------------------------------------------------- wait
struct Stats {
    double med, p99, mx, mean;
};
Stats stats(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    double m = 0;
    for (double x : v) m += x;
    return {v[v.size() / 2], v[std::min(v.size() - 1, v.size() * 99 / 100)], v.back(), m / v.size()};
}
double thread_cpu_us() {
    FILETIME c, e, k, u;
    GetThreadTimes(GetCurrentThread(), &c, &e, &k, &u);
    auto f = [](FILETIME t) { return ((uint64_t)t.dwHighDateTime << 32 | t.dwLowDateTime) / 10.0; };
    return f(k) + f(u);
}

int mode_wait(const std::string& flag, bool use_pdl, bool high) {
    unsigned fl = flag == "spin" ? cudaDeviceScheduleSpin : flag == "yield" ? cudaDeviceScheduleYield
                : flag == "block" ? cudaDeviceScheduleBlockingSync : cudaDeviceScheduleAuto;
    CK(cudaSetDeviceFlags(fl | cudaDeviceMapHost));   // before anything creates the context
    CK(cudaSetDevice(0));
    CK(cudaDeviceGetAttribute(&g_sms, cudaDevAttrMultiProcessorCount, 0));
    SetThreadAffinityMask(GetCurrentThread(), 1ull << 19);   // an X925 core
    if (high) {   // other jobs may load every core; a server would raise its waiting thread the same way
        SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    }
    Pass p = make_pass();
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    Launcher L(p);
    unsigned *flag_h, *flag_d;
    CK(cudaHostAlloc(&flag_h, 64, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer(&flag_d, flag_h, 0));
    *(volatile unsigned*)flag_h = 0;
    // the watcher: a second thread on another X925 core notes when the done word changes
    std::atomic<bool> stop{false};
    static volatile double seen_at[1 << 16];   // written by the watcher, read by the main thread
    std::thread watcher([&] {
        SetThreadAffinityMask(GetCurrentThread(), 1ull << 18);
        if (high) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
        unsigned last = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            const unsigned v = *(volatile unsigned*)flag_h;
            if (v != last) {
                seen_at[v & 0xFFFF] = qpc_us();
                last = v;
            }
        }
    });
    unsigned seq = 0;
    bool ok = true;
    for (int which = 0; which < 2; ++which) {   // 0: the 400-kernel pass, 1: one empty kernel
        cudaGraph_t g;
        cudaGraphExec_t ge;
        Variant v;
        v.blocks = 192, v.threads = 256, v.mode = use_pdl ? 2 : 0, v.pdl = use_pdl;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        if (which == 0) L.enqueue(s, v, false);
        else empty_kernel<<<1, 32, 0, s>>>();
        done_kernel<<<1, 1, 0, s>>>(flag_d, 0);   // value set per run below through a node update
        CK(cudaStreamEndCapture(s, &g));
        CK(cudaGraphInstantiate(&ge, g, 0));
        CK(cudaGraphUpload(ge, s));
        // the done node is the graph's only sink; find it to update its value per run
        cudaGraphNode_t done_node = nullptr;
        {
            size_t n = 0;
            CK(cudaGraphGetNodes(g, nullptr, &n));
            std::vector<cudaGraphNode_t> nodes(n);
            CK(cudaGraphGetNodes(g, nodes.data(), &n));
            for (auto nd : nodes) {
                cudaGraphNodeType t;
                CK(cudaGraphNodeGetType(nd, &t));
                if (t != cudaGraphNodeTypeKernel) continue;
                cudaKernelNodeParams kp{};
                CK(cudaGraphKernelNodeGetParams(nd, &kp));
                if (kp.func == (void*)done_kernel) done_node = nd;
            }
        }
        auto set_done = [&](unsigned val) {
            volatile unsigned* fp = flag_d;
            void* kp[2] = {(void*)&fp, &val};
            cudaKernelNodeParams np{};
            np.func = (void*)done_kernel;
            np.gridDim = dim3(1);
            np.blockDim = dim3(1);
            np.kernelParams = kp;
            CK(cudaGraphExecKernelNodeSetParams(ge, done_node, &np));
        };
        const char* methods[] = {"cudaStreamSynchronize", "cudaEventSynchronize", "cudaStreamQuery poll",
                                 "spin on word (+1 cudaStreamQuery)", "spin on word, no CUDA call"};
        cudaEvent_t ev_end, ev_a, ev_b;
        CK(cudaEventCreateWithFlags(&ev_end, cudaEventDisableTiming));
        CK(cudaEventCreate(&ev_a));
        CK(cudaEventCreate(&ev_b));
        for (int m = 0; m < 5; ++m) {
            const int runs = which == 0 ? (m == 0 ? 1000 : 250) : 1000;
            std::vector<double> launch_us, total_us, lat_us, gpu_ms;
            int timeouts = 0;
            double cpu0 = thread_cpu_us(), wall0 = qpc_us(), wait_wall = 0, wait_cpu = 0;
            (void)cpu0, (void)wall0;
            for (int r = 0; r < runs; ++r) {
                const unsigned val = ++seq;
                set_done(val);
                if (m == 0 && which == 0) CK(cudaEventRecord(ev_a, s));
                const double a = qpc_us();
                CK(cudaGraphLaunch(ge, s));
                const double b = qpc_us();
                if (m == 1 || (m == 0 && which == 0)) CK(cudaEventRecord(m == 1 ? ev_end : ev_b, s));
                const double wc0 = thread_cpu_us();
                if (m == 0) CK(cudaStreamSynchronize(s));
                else if (m == 1) CK(cudaEventSynchronize(ev_end));
                else if (m == 2) {
                    while (cudaStreamQuery(s) == cudaErrorNotReady) {}
                } else {
                    if (m == 3) (void)cudaStreamQuery(s);
                    while (*(volatile unsigned*)flag_h != val) {
                        if (qpc_us() - b > 100000) {
                            ++timeouts;
                            break;
                        }
                    }
                }
                const double c = qpc_us();
                wait_cpu += thread_cpu_us() - wc0;
                wait_wall += c - b;
                if (m >= 3) CK(cudaStreamSynchronize(s));   // keep runs separate
                // the watcher may lag behind a spinning main thread by a few hundred ns; wait for its note
                const double t_w = qpc_us();
                while (seen_at[val & 0xFFFF] == 0 && qpc_us() - t_w < 1e5) {}
                const double seen = seen_at[val & 0xFFFF];
                seen_at[val & 0xFFFF] = 0;
                launch_us.push_back(b - a);
                total_us.push_back(c - a);
                lat_us.push_back(c - seen);
                if (m == 0 && which == 0) {
                    float ms = 0;
                    CK(cudaEventElapsedTime(&ms, ev_a, ev_b));
                    gpu_ms.push_back(ms);
                }
            }
            if (which == 0) ok &= check(p, methods[m], 1, kZeros, kZeros);
            const Stats L1 = stats(launch_us), T = stats(total_us), W = stats(lat_us);
            char name[96];
            std::snprintf(name, sizeof name, "%s%s%s: %s", flag.c_str(), high ? " hi" : "", which == 0 ? (use_pdl ? " pass+PDL" : " pass") : " empty",
                          methods[m]);
            std::printf("RESULT %-52s | launch %5.1f us | launch->host knows med %8.1f mean %8.1f p99 %8.1f max %8.1f us | "
                        "GPU end->host knows med %6.1f p99 %6.1f max %7.1f us | wait CPU %3.0f%% | timeouts %d\n",
                        name, L1.med, T.med, T.mean, T.p99, T.mx, W.med, W.p99, W.mx, 100.0 * wait_cpu / wait_wall, timeouts);
            if (!gpu_ms.empty()) {
                const Stats G = stats(gpu_ms);
                std::printf("RESULT %-52s | GPU pass med %7.3f ms | p99 %7.3f | max %7.3f | p99-med %6.1f us\n",
                            (flag + " pass jitter (events, 1000 runs)").c_str(), G.med, G.p99, G.mx, (G.p99 - G.med) * 1000);
            }
        }
        // queued back to back: what the host round trip between passes costs
        if (which == 0) {
            const int n = 100;
            lab::Timing q = lab::time_gpu([&] { for (int r = 0; r < n; ++r) CK(cudaGraphLaunch(ge, s)); }, 3, s);
            std::vector<double> each;
            const double a = qpc_us();
            for (int r = 0; r < n; ++r) {
                CK(cudaGraphLaunch(ge, s));
                CK(cudaStreamSynchronize(s));
            }
            const double per_waited = (qpc_us() - a) / n;
            std::printf("RESULT %-52s | queued %8.1f us per pass | launch+wait each %8.1f us per pass | host round trip costs %6.1f us\n",
                        (flag + " 100 passes back to back").c_str(), q.median_ms * 1000 / n, per_waited, per_waited - q.median_ms * 1000 / n);
        }
        CK(cudaEventDestroy(ev_end));
        CK(cudaEventDestroy(ev_a));
        CK(cudaEventDestroy(ev_b));
        CK(cudaGraphExecDestroy(ge));
        CK(cudaGraphDestroy(g));
    }
    stop = true;
    watcher.join();
    CK(cudaStreamDestroy(s));
    std::printf("wait check: %s\n", ok ? "all checksums correct" : "WRONG CHECKSUMS");
    return ok ? 0 : 1;
}

// ---------------------------------------------------------------- cond: a WHILE node runs the pass N times
__global__ void set_kernel(unsigned* ctr, unsigned n) {
    ctr[0] = n;
    ctr[1] = 0;
}
__global__ void countdown_kernel(cudaGraphConditionalHandle h, unsigned* left, unsigned* done) {
    *done += 1;
    if (--*left == 0) cudaGraphSetConditional(h, 0);
}

int mode_cond() {
    Pass p = make_pass();
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    Launcher L(p);
    unsigned* ctr;
    CK(cudaMalloc(&ctr, 8));
    bool ok = true;
    for (int body = 0; body < 3; ++body) {   // 0: empty kernel, 1: the pass, 2: the pass with PDL overlap
        cudaGraph_t g;
        CK(cudaGraphCreate(&g, 0));
        cudaGraphConditionalHandle h;
        cudaError_t e = cudaGraphConditionalHandleCreate(&h, g, 1, cudaGraphCondAssignDefault);
        if (e != cudaSuccess) {
            std::printf("RESULT %-44s | not available: %s\n", "WHILE node handle", cudaGetErrorString(e));
            return 1;
        }
        cudaGraphNodeParams np{};
        np.type = cudaGraphNodeTypeConditional;
        np.conditional.handle = h;
        np.conditional.type = cudaGraphCondTypeWhile;
        np.conditional.size = 1;
        cudaGraphNode_t cn;
        e = cudaGraphAddNode(&cn, g, nullptr, nullptr, 0, &np);
        if (e != cudaSuccess) {
            std::printf("RESULT %-44s | not available: %s\n", "WHILE node", cudaGetErrorString(e));
            return 1;
        }
        cudaGraph_t bodyg = np.conditional.phGraph_out[0];
        CK(cudaStreamBeginCaptureToGraph(s, bodyg, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
        Variant v;
        v.blocks = 192, v.threads = 256, v.mode = body == 2 ? 2 : 0, v.pdl = body == 2;
        if (body == 0) empty_kernel<<<1, 32, 0, s>>>();
        else L.enqueue(s, v, false);
        countdown_kernel<<<1, 1, 0, s>>>(h, ctr, ctr + 1);
        cudaGraph_t cap;
        e = cudaStreamEndCapture(s, &cap);
        if (e != cudaSuccess) {
            std::printf("RESULT %-44s | capture into the body failed: %s\n", body == 2 ? "WHILE body with PDL" : "WHILE body", cudaGetErrorString(e));
            cudaGetLastError();
            CK(cudaGraphDestroy(g));
            continue;
        }
        cudaGraphExec_t ge;
        e = cudaGraphInstantiate(&ge, g, 0);
        if (e != cudaSuccess) {
            std::printf("RESULT %-44s | instantiate failed: %s\n", body == 2 ? "WHILE body with PDL" : "WHILE body", cudaGetErrorString(e));
            cudaGetLastError();
            CK(cudaGraphDestroy(g));
            continue;
        }
        // reference: the same body as an ordinary graph, launched N times from the host
        cudaGraphExec_t one = nullptr;
        if (body > 0) one = L.capture(s, v);
        for (unsigned n : {1u, 10u, 50u, 1000u}) {
            if (body > 0 && n > 50) continue;
            auto run = [&] {
                set_kernel<<<1, 1, 0, s>>>(ctr, n);
                CK(cudaGraphLaunch(ge, s));
            };
            lab::Timing t = lab::time_gpu(run, 5, s);
            unsigned got[2];
            CK(cudaMemcpy(got, ctr, 8, cudaMemcpyDeviceToHost));
            const bool good = got[0] == 0 && got[1] == n;
            ok &= good;
            if (body > 0) ok &= check(p, "WHILE body", 1, kZeros, kZeros);
            double ref = 0;
            if (body > 0) {
                lab::Timing r = lab::time_gpu([&] { for (unsigned i = 0; i < n; ++i) CK(cudaGraphLaunch(one, s)); }, 5, s);
                ref = r.median_ms * 1000 / n;
            }
            char name[80];
            std::snprintf(name, sizeof name, "WHILE x%u, body %s", n, body == 0 ? "empty kernel" : body == 1 ? "pass" : "pass+PDL");
            std::printf("RESULT %-44s | %9.2f us per iteration | host-launched graphs %9.2f us per pass | rounds counted %u: %s\n",
                        name, t.median_ms * 1000 / n, ref, got[1], good ? "ok" : "WRONG");
        }
        if (one) CK(cudaGraphExecDestroy(one));
        CK(cudaGraphExecDestroy(ge));
        CK(cudaGraphDestroy(g));
    }
    CK(cudaStreamDestroy(s));
    std::printf("cond check: %s\n", ok ? "all correct" : "WRONG");
    return ok ? 0 : 1;
}

}   // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2) {
        std::fprintf(stderr, "usage: see the head of graph.cu\n");
        return 2;
    }
    const std::string mode = argv[1];
    if (mode == "wait" && argc >= 3) {
        bool pdl = false, high = false;
        for (int i = 3; i < argc; ++i) pdl |= std::string(argv[i]) == "pdl", high |= std::string(argv[i]) == "hi";
        return mode_wait(argv[2], pdl, high);
    }
    CK(cudaSetDevice(0));
    CK(cudaDeviceGetAttribute(&g_sms, cudaDevAttrMultiProcessorCount, 0));
    if (mode == "sweep") return mode_sweep();
    if (mode == "params") return mode_params();
    if (mode == "cond") return mode_cond();
    std::fprintf(stderr, "bad arguments\n");
    return 2;
}
