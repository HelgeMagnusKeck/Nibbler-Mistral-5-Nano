// golden.h - reads the golden file of tools/vision/vision_ref.py (a safetensors file: U8 patch pixels, I64 grids,
// F32 outputs) and compares a GPU result with it. Test code only.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "src/gpu/result.h"
#include "src/json/json.h"

namespace fp4::vision::test {

struct Tensor {
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<unsigned char> data;
    int64_t elements() const {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
    template <class T>
    const T* as() const { return reinterpret_cast<const T*>(data.data()); }
};

inline Result<std::map<std::string, Tensor>> read_safetensors(const std::filesystem::path& path) {
#ifdef _MSC_VER
    std::FILE* f = _wfopen(path.c_str(), L"rb");
#else
    std::FILE* f = std::fopen(path.c_str(), "rb");
#endif
    if (!f) return fail("cannot open {}", path.string());
    std::vector<unsigned char> all;
    unsigned char buf[1 << 16];
    for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) all.insert(all.end(), buf, buf + n);
    std::fclose(f);
    if (all.size() < 8) return fail("{} is too short", path.string());
    uint64_t hlen = 0;
    std::memcpy(&hlen, all.data(), 8);
    if (8 + hlen > all.size()) return fail("{}: bad header length", path.string());
    const std::string header(reinterpret_cast<const char*>(all.data() + 8), hlen);
    json::Document doc;
    if (!doc.parse(header)) return fail("{}: header is not JSON", path.string());
    std::map<std::string, Tensor> out;
    const size_t base = 8 + hlen;
    for (const json::Member& m : doc.root().members()) {
        if (m.key == "__metadata__") continue;
        Tensor t;
        t.dtype = std::string(m.value["dtype"].as_string());
        for (const json::Value& d : m.value["shape"].items()) t.shape.push_back(d.as_int64());
        const int64_t b = m.value["data_offsets"][size_t{0}].as_int64();
        const int64_t e = m.value["data_offsets"][size_t{1}].as_int64();
        if (b < 0 || e < b || base + e > all.size()) return fail("{}: {} lies outside the file", path.string(), m.key);
        t.data.assign(all.begin() + base + b, all.begin() + base + e);
        out.emplace(std::string(m.key), std::move(t));
    }
    return out;
}

// How far `got` lies from `ref` (both [rows][width]): the numbers the test prints and checks.
struct Diff {
    double max_abs = 0, max_ref = 0, rel_rms = 0, min_cos = 1, mean_cos = 0;
    int worst_row = -1;
    double rel_max() const { return max_ref > 0 ? max_abs / max_ref : 0; }
};

inline Diff compare(const float* got, const float* ref, int rows, int width) {
    Diff d;
    double se = 0, sr = 0, cos_sum = 0;
    for (int r = 0; r < rows; ++r) {
        double dot = 0, ng = 0, nr = 0;
        for (int c = 0; c < width; ++c) {
            const double g = got[static_cast<size_t>(r) * width + c], x = ref[static_cast<size_t>(r) * width + c];
            const double e = std::fabs(g - x);
            if (!(e <= d.max_abs)) d.max_abs = e;   // also catches NaN
            d.max_ref = std::fmax(d.max_ref, std::fabs(x));
            se += (g - x) * (g - x);
            sr += x * x;
            dot += g * x, ng += g * g, nr += x * x;
        }
        const double cs = dot / std::sqrt(ng * nr);
        cos_sum += cs;
        if (!(cs >= d.min_cos)) d.min_cos = cs, d.worst_row = r;
    }
    d.rel_rms = std::sqrt(se / sr);
    d.mean_cos = cos_sum / rows;
    return d;
}

}  // namespace fp4::vision::test
