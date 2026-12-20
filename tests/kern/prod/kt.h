// kt.h - what the kernel tests of the prod, moe and head families share: error checks, a seeded generator, host
// f16/bf16/E2M1/E4M3 conversions, a minimal checkpoint tensor reader (a local stand-in for src/load: it reads one
// tensor's bytes by the file and offset of docs/spec/tensors-main.tsv), PDL graph timing and a thread pool loop.
#pragma once

#include "src/model/devdirs.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));        \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

namespace kt {

inline const std::string kModelDirS = ::fp4::model::dev_model_dir();
inline const char* kModelDir = kModelDirS.c_str();

struct Rng {
    uint64_t s;
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    double uni() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
    double gauss() {
        const double u1 = uni() + 1e-300, u2 = uni();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
    int below(int n) { return static_cast<int>((next() >> 20) % static_cast<uint64_t>(n)); }
};

inline float bf16_to_f(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline uint16_t f_to_bf16(float f) {   // round to nearest even (finite inputs)
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFF + ((u >> 16) & 1);
    return static_cast<uint16_t>(u >> 16);
}
inline float bf16_round(float f) { return bf16_to_f(f_to_bf16(f)); }
inline uint16_t f_to_f16(float f) {
    const __half h = __float2half_rn(f);
    uint16_t r;
    std::memcpy(&r, &h, 2);
    return r;
}
inline float f16_to_f(uint16_t b) {
    __half h;
    std::memcpy(&h, &b, 2);
    return __half2float(h);
}
inline float f16_round(float f) { return f16_to_f(f_to_f16(f)); }

inline double e2m1(int nib) {
    static const double v[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    return (nib & 8 ? -1.0 : 1.0) * v[nib & 7];
}
inline double e4m3(int b) {
    const int e = (b >> 3) & 15, m = b & 7;
    const double v = e == 0 ? m * std::ldexp(1.0, -9) : (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
    return b & 0x80 ? -v : v;
}

// Runs f(i) for i in [0, n) on all cores.
inline void parallel_for(int n, const std::function<void(int)>& f) {
    const int nt = std::max(1, std::min(n, static_cast<int>(std::thread::hardware_concurrency())));
    std::vector<std::thread> th;
    std::atomic<int> next{0};
    for (int k = 0; k < nt; ++k)
        th.emplace_back([&] {
            for (int i; (i = next.fetch_add(1)) < n;) f(i);
        });
    for (auto& t : th) t.join();
}

// Tensor index of the checkpoint from docs/spec/tensors-main.tsv (name, dtype, shape, bytes, file, offset).
struct Tensor {
    std::string dtype, shape, file;
    size_t bytes = 0;
    long long offset = 0;
};
class Ckpt {
public:
    explicit Ckpt(const std::string& repo) {
        FILE* f = std::fopen((repo + "/docs/spec/tensors-main.tsv").c_str(), "rb");
        if (!f) {
            std::printf("FAIL cannot open tensors-main.tsv\n");
            std::exit(1);
        }
        std::string all;
        char buf[1 << 16];
        for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) all.append(buf, n);
        std::fclose(f);
        size_t p = all.find('\n') + 1;
        while (p < all.size()) {
            const size_t e = all.find('\n', p);
            const std::string line = all.substr(p, (e == std::string::npos ? all.size() : e) - p);
            p = e == std::string::npos ? all.size() : e + 1;
            std::vector<std::string> c;
            for (size_t a = 0;;) {
                const size_t b = line.find('\t', a);
                c.push_back(line.substr(a, b == std::string::npos ? std::string::npos : b - a));
                if (b == std::string::npos) break;
                a = b + 1;
            }
            if (c.size() < 6) continue;
            Tensor t;
            t.dtype = c[1], t.shape = c[2], t.bytes = std::stoull(c[3]), t.file = c[4], t.offset = std::stoll(c[5]);
            map_[c[0]] = t;
        }
    }
    const Tensor& find(const std::string& name) const {
        auto it = map_.find(name);
        if (it == map_.end()) {
            std::printf("FAIL tensor %s not in the index\n", name.c_str());
            std::exit(1);
        }
        return it->second;
    }
    std::vector<uint8_t> read(const std::string& name) const {
        const Tensor& t = find(name);
        std::vector<uint8_t> v(t.bytes);
        read_into(t, v.data());
        return v;
    }
    void read_into(const Tensor& t, void* dst) const {
        const std::string path = std::string(kModelDir) + "/" + t.file;
        FILE* f = std::fopen(path.c_str(), "rb");
#ifdef _MSC_VER
        if (!f || _fseeki64(f, t.offset, SEEK_SET) != 0 || std::fread(dst, 1, t.bytes, f) != t.bytes) {
#else   // glibc: fseeko with its 64-bit off_t
        if (!f || fseeko(f, static_cast<off_t>(t.offset), SEEK_SET) != 0 || std::fread(dst, 1, t.bytes, f) != t.bytes) {
#endif
            std::printf("FAIL reading %s\n", path.c_str());
            std::exit(1);
        }
        std::fclose(f);
    }
    float scalar_f32(const std::string& name) const {
        float v;
        const Tensor& t = find(name);
        if (t.bytes != 4) std::exit(1);
        read_into(t, &v);
        return v;
    }

private:
    std::unordered_map<std::string, Tensor> map_;
};

struct Timing {
    double best_ms = 0, median_ms = 0;
};

// Captures record(stream) into a graph, runs it twice, then `reps` times between events. Returns best and median.
inline Timing time_graph(const std::function<void(cudaStream_t)>& record, int reps = 10) {
    CK(cudaDeviceSynchronize());   // a non-blocking stream does not wait for earlier default-stream copies
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    record(s);
    CK(cudaStreamEndCapture(s, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaGraphUpload(ge, s));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    CK(cudaGraphLaunch(ge, s));
    CK(cudaGraphLaunch(ge, s));
    CK(cudaStreamSynchronize(s));
    std::vector<double> ms;
    for (int r = 0; r < reps; ++r) {
        CK(cudaEventRecord(a, s));
        CK(cudaGraphLaunch(ge, s));
        CK(cudaEventRecord(b, s));
        CK(cudaEventSynchronize(b));
        float t = 0;
        CK(cudaEventElapsedTime(&t, a, b));
        ms.push_back(t);
    }
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    CK(cudaGraphExecDestroy(ge));
    CK(cudaGraphDestroy(g));
    CK(cudaStreamDestroy(s));
    std::sort(ms.begin(), ms.end());
    return {ms.front(), ms[ms.size() / 2]};
}

// Runs record(stream) once through a graph (so PDL edges are real) and waits.
inline void run_graph_once(const std::function<void(cudaStream_t)>& record) {
    CK(cudaDeviceSynchronize());   // pageable cudaMemcpy may return before its DMA lands; see time_graph
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    record(s);
    CK(cudaStreamEndCapture(s, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaGraphLaunch(ge, s));
    CK(cudaStreamSynchronize(s));
    CK(cudaGraphExecDestroy(ge));
    CK(cudaGraphDestroy(g));
    CK(cudaStreamDestroy(s));
}

// Row gate tests (src/kern/prod/prod.h RowGate): a stand-in for gdn::chunk. CTA w of the grid copies its K / gridDim.x
// columns of src rows 0..rows-1 into dst, 8 rows at a time; after each tile it stores the end row with release at
// done[w] (0x40000000 = kRowsDone after the last) and sleeps `ns`, so that a gated product behind it (PDL) has to wait
// for its rows. Triggers its dependents at the start, as the scan does.
__global__ void gate_writer_kernel(const uint16_t* src, uint16_t* dst, int K, int rows, unsigned* done, int ns) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    asm volatile("griddepcontrol.wait;" ::: "memory");
    const int w = blockIdx.x, cols = K / gridDim.x;
    for (int r0 = 0; r0 < rows; r0 += 8) {
        const int nr = rows - r0 < 8 ? rows - r0 : 8;
        for (int i = threadIdx.x; i < nr * cols; i += blockDim.x) {
            const size_t o = static_cast<size_t>(r0 + i / cols) * K + static_cast<size_t>(w) * cols + i % cols;
            dst[o] = src[o];
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            const unsigned v = r0 + 8 >= rows ? 0x40000000u : static_cast<unsigned>(r0 + nr);
            asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(done + w), "r"(v) : "memory");
        }
        if (ns > 0) __nanosleep(ns);
    }
    if (rows <= 0 && threadIdx.x == 0) asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(done + w), "r"(0x40000000u) : "memory");
}

// One gated case: dst (rows cap x K bf16) = NaN, y (cap x M f32) = 0xFF bytes; then the writer (32 CTAs, `live` rows
// of src) and `product(stream, pdl)` (the gated product of dst into y at cap rows, n_live = live), in a PDL graph
// (pdl) or in stream order. True when y's live rows equal `want`, rows beyond are untouched, and the gate's 33
// words (done[32], exits) are zero again. `words` must be zero before.
inline bool gate_case(const uint16_t* src, uint16_t* dst, int K, int M, int cap, int live, float* y, const float* want,
                      unsigned* words, bool pdl, const std::function<void(cudaStream_t, bool)>& product, size_t* bad) {
    CK(cudaMemset(dst, 0xFF, static_cast<size_t>(cap) * K * 2));
    CK(cudaMemset(y, 0xFF, static_cast<size_t>(cap) * M * 4));
    CK(cudaDeviceSynchronize());
    auto record = [&](cudaStream_t s) {
        gate_writer_kernel<<<32, 128, 0, s>>>(src, dst, K, live, words, 3000);
        CK(cudaGetLastError());
        product(s, pdl);
    };
    if (pdl) {
        run_graph_once(record);
    } else {
        record(nullptr);
        CK(cudaDeviceSynchronize());
    }
    std::vector<float> got(static_cast<size_t>(cap) * M);
    CK(cudaMemcpy(got.data(), y, got.size() * 4, cudaMemcpyDeviceToHost));
    std::vector<unsigned> wv(33);
    CK(cudaMemcpy(wv.data(), words, 33 * 4, cudaMemcpyDeviceToHost));
    *bad = 0;
    for (size_t i = 0; i < static_cast<size_t>(live) * M; ++i) *bad += std::memcmp(&got[i], &want[i], 4) != 0;
    for (size_t i = static_cast<size_t>(live) * M; i < got.size(); ++i) {
        uint32_t u;
        std::memcpy(&u, &got[i], 4);
        *bad += u != 0xFFFFFFFFu;
    }
    for (unsigned v : wv) *bad += v != 0;
    return *bad == 0;
}

// The raw read ceiling of lab/common (grid-stride 16-byte streaming loads), best of 10, GB/s.
__global__ void raw_read_kernel(const uint4* __restrict__ p, size_t n, unsigned* out) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    unsigned acc = 0;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += stride) {
        const uint4 a = __ldcs(p + i);
        acc ^= a.x ^ a.w;
    }
    if (acc == 0x9E3779B9u) out[0] = acc;
}
inline double raw_read_gbs(const void* p, size_t bytes) {
    unsigned* scratch;
    CK(cudaMalloc(&scratch, 64));
    int sms = 0;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    const Timing t = time_graph([&](cudaStream_t s) {
        raw_read_kernel<<<sms * 16, 512, 0, s>>>(static_cast<const uint4*>(p), bytes / 16, scratch);
    });
    CK(cudaFree(scratch));
    return static_cast<double>(bytes) / t.best_ms / 1e6;
}

template <class T>
T* dev_upload(const std::vector<T>& v) {
    T* p = nullptr;
    CK(cudaMalloc(&p, std::max<size_t>(16, v.size() * sizeof(T))));
    if (!v.empty()) CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template <class T>
std::vector<T> dev_download(const T* p, size_t n) {
    std::vector<T> v(n);
    CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

}  // namespace kt
