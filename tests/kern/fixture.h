// fixture.h - for the kernel-family tests: reads the named-array files written by tests/kern/fixture.py, reads
// checkpoint tensors by name (docs/spec/tensors-main.tsv gives file and offset), and small timing / check helpers.
#pragma once

#include "src/model/devdirs.h"
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdarg>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));        \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

namespace fp4::fix {

inline const std::string kCheckpointDir = ::fp4::model::dev_model_dir() + "/";
inline const char* kCheckpoint = kCheckpointDir.c_str();

struct Array {
    uint32_t dtype = 0;   // 0 f32, 1 f64, 2 i32, 3 u8, 4 u16, 5 u64
    std::vector<uint64_t> dims;
    std::vector<uint8_t> data;
    template <class T>
    const T* as() const { return reinterpret_cast<const T*>(data.data()); }
    size_t count() const {
        size_t n = 1;
        for (auto d : dims) n *= d;
        return n;
    }
};

class Fixture {
public:
    bool load(const std::string& path) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        char magic[8];
        if (std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "FP4FIX01", 8) != 0) return std::fclose(f), false;
        static const size_t kSize[] = {4, 8, 4, 1, 2, 8};
        for (;;) {
            uint32_t nl;
            if (std::fread(&nl, 4, 1, f) != 1) break;
            std::string name(nl, '\0');
            uint32_t hdr[2];
            if (std::fread(name.data(), 1, nl, f) != nl || std::fread(hdr, 4, 2, f) != 2) return std::fclose(f), false;
            Array a;
            a.dtype = hdr[0];
            a.dims.resize(hdr[1]);
            if (hdr[1] && std::fread(a.dims.data(), 8, hdr[1], f) != hdr[1]) return std::fclose(f), false;
            a.data.resize(a.count() * kSize[a.dtype]);
            if (std::fread(a.data.data(), 1, a.data.size(), f) != a.data.size()) return std::fclose(f), false;
            arrays_[name] = std::move(a);
        }
        std::fclose(f);
        return true;
    }
    const Array& get(const std::string& name) const {
        auto it = arrays_.find(name);
        if (it == arrays_.end()) {
            std::fprintf(stderr, "fixture has no array '%s'\n", name.c_str());
            std::exit(1);
        }
        return it->second;
    }

private:
    std::map<std::string, Array> arrays_;
};

struct TensorLoc {
    std::string file;
    uint64_t bytes = 0, offset = 0;
};

inline bool find_tensor(const std::string& name, TensorLoc& loc) {
    static std::map<std::string, TensorLoc> index;
    if (index.empty()) {
        FILE* f = std::fopen(FP4_REPO_DIR "/docs/spec/tensors-main.tsv", "rb");
        if (!f) return false;
        char line[1024];
        while (std::fgets(line, sizeof line, f)) {
            char* cols[6];
            int n = 0;
            for (char* p = line; n < 6;) {
                cols[n++] = p;
                char* tab = std::strchr(p, '\t');
                if (!tab) break;
                *tab = 0;
                p = tab + 1;
            }
            if (n < 6) continue;
            TensorLoc l;
            l.bytes = std::strtoull(cols[3], nullptr, 10);
            l.file = cols[4];
            l.offset = std::strtoull(cols[5], nullptr, 10);
            index.emplace(cols[0], l);
        }
        std::fclose(f);
    }
    auto it = index.find(name);
    if (it == index.end()) return false;
    loc = it->second;
    return true;
}

inline bool read_range(const std::string& file, uint64_t offset, uint64_t bytes, void* dst) {
    FILE* f = std::fopen((std::string(kCheckpoint) + file).c_str(), "rb");
    if (!f) return false;
#ifdef _MSC_VER
    bool ok = _fseeki64(f, (long long)offset, SEEK_SET) == 0 && std::fread(dst, 1, bytes, f) == bytes;
#else   // glibc: fseeko with its 64-bit off_t
    bool ok = fseeko(f, (off_t)offset, SEEK_SET) == 0 && std::fread(dst, 1, bytes, f) == bytes;
#endif
    std::fclose(f);
    return ok;
}

inline std::vector<uint8_t> read_tensor(const std::string& name) {
    TensorLoc l;
    std::vector<uint8_t> v;
    if (!find_tensor(name, l)) {
        std::fprintf(stderr, "tensor %s not in tensors-main.tsv\n", name.c_str());
        std::exit(1);
    }
    v.resize(l.bytes);
    if (!read_range(l.file, l.offset, l.bytes, v.data())) {
        std::fprintf(stderr, "cannot read %s\n", name.c_str());
        std::exit(1);
    }
    return v;
}

template <class T>
T* to_device(const std::vector<T>& h) {
    T* d = nullptr;
    CK(cudaMalloc(&d, h.size() * sizeof(T)));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

template <class T>
std::vector<T> to_host(const T* d, size_t n) {
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

// Best and median of `reps` timed runs of fn (after two warm-ups), milliseconds.
template <class F>
std::pair<double, double> time_ms(F&& fn, int reps, cudaStream_t s) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    fn();
    fn();
    CK(cudaStreamSynchronize(s));
    std::vector<double> ms;
    for (int r = 0; r < reps; ++r) {
        CK(cudaEventRecord(a, s));
        fn();
        CK(cudaEventRecord(b, s));
        CK(cudaEventSynchronize(b));
        float t = 0;
        CK(cudaEventElapsedTime(&t, a, b));
        ms.push_back(t);
    }
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    std::sort(ms.begin(), ms.end());
    return {ms.front(), ms[ms.size() / 2]};
}

// Pass/fail bookkeeping: every check prints one line.
struct Checks {
    int failed = 0, run = 0;
    void check(bool ok, const char* fmt, ...) {
        ++run;
        if (!ok) ++failed;
        std::printf("%s ", ok ? "CHECK ok  " : "CHECK FAIL");
        va_list ap;
        va_start(ap, fmt);
        std::vprintf(fmt, ap);
        va_end(ap);
        std::printf("\n");
        std::fflush(stdout);
    }
};

}  // namespace fp4::fix
