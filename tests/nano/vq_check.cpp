// vq_check.cpp - Flash's hVQ expert parts against src/nano/vq_gguf.h, on the CPU.
//
// usage: nano_vq_check <part.gguf>... [--expert E]
// Per part: the metadata and the tensor table (vq::read, vq::layout), every expert matrix's 128-byte header
// (vq::parse_mat: offsets, rows, columns, total bytes within the table's size), the codebooks' sizes. Then expert E's
// w1 (default 0) decoded on the CPU from the documented rule, W[r][8j + d] = gain[r] (C1[i1][d] (+ C2[i2][d])): its
// first rows' norms, the count of dead rows (gain 0), and that every 13-bit index is below 8,192.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "src/nano/dims.h"
#include "src/nano/vq_gguf.h"

namespace {

using namespace fp4::nano;

float e4m3(uint8_t c) {   // E4M3FN: no infinities, 0x7F / 0xFF NaN
    const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
    if (e == 15 && m == 7) return NAN;
    const float v = e == 0 ? std::ldexp(static_cast<float>(m) / 8.0f, -6) : std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
    return s ? -v : v;
}
float f16(uint16_t h) {
    const int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
    float v = e == 0 ? std::ldexp(static_cast<float>(m), -24) : e == 31 ? INFINITY : std::ldexp(1.0f + static_cast<float>(m) / 1024.0f, e - 15);
    return s ? -v : v;
}

bool pread(std::FILE* f, uint64_t off, void* p, uint64_t n) {
    return fseeko(f, static_cast<off_t>(off), SEEK_SET) == 0 && std::fread(p, 1, n, f) == n;
}

int check(const char* path, int expert) {
    auto file = vq::read(path);
    if (!file) { std::fprintf(stderr, "%s\n", file.error().message.c_str()); return 1; }
    auto lay = vq::layout(*file, kExperts, kLatent, kExpertHidden);
    if (!lay) { std::fprintf(stderr, "%s\n", lay.error().message.c_str()); return 1; }
    const vq::Layer& L = *lay;
    std::FILE* f = std::fopen(path, "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path); return 1; }
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> closer(f, std::fclose);
    if (L.book->bytes < vq::kBookBytes || (L.rbook && L.rbook->bytes < vq::kResBookBytes)) { std::fprintf(stderr, "%s: codebook short\n", path); return 1; }
    uint64_t main_bytes = 0, res_bytes = 0;
    uint8_t h[128];
    for (int e = 0; e < kExperts; ++e) {
        const vq::Tensor* mats[4] = {L.w1[e], L.w2[e], L.version == 2 ? L.w1r[e] : nullptr, L.version == 2 ? L.w2r[e] : nullptr};
        for (int k = 0; k < 4; ++k) {
            const vq::Tensor* t = mats[k];
            if (!t) continue;
            if (!pread(f, t->offset, h, 128)) { std::fprintf(stderr, "%s: read %s\n", path, t->name.c_str()); return 1; }
            auto m = vq::parse_mat(h, t->name);
            if (!m) { std::fprintf(stderr, "%s\n", m.error().message.c_str()); return 1; }
            const uint32_t R = (k & 1) ? kLatent : kExpertHidden, C = (k & 1) ? kExpertHidden : kLatent;
            if (m->rows != R || m->cols != C || m->residual != (k >= 2) || m->total > t->bytes) {
                std::fprintf(stderr, "%s: %s header %u x %u, total %llu of %llu\n", path, t->name.c_str(), m->rows, m->cols,
                             (unsigned long long)m->total, (unsigned long long)t->bytes);
                return 1;
            }
            (k >= 2 ? res_bytes : main_bytes) += m->total;
        }
    }
    std::printf("%s: layer %d, version %d, %zu tensors; experts' GVQ1 %.3f GiB, GVR1 %.3f GiB\n", path, L.layer, L.version,
                file->tensors.size(), main_bytes / 1073741824.0, res_bytes / 1073741824.0);

    // Expert `expert`'s w1, decoded.
    std::vector<uint8_t> book(vq::kBookBytes), rbook(vq::kResBookBytes);
    if (!pread(f, L.book->offset, book.data(), book.size())) return 1;
    if (L.rbook && !pread(f, L.rbook->offset, rbook.data(), rbook.size())) return 1;
    const vq::Tensor* t = L.w1[expert];
    std::vector<uint8_t> pay(t->bytes);
    if (!pread(f, t->offset, pay.data(), pay.size())) return 1;
    auto m = vq::parse_mat(pay.data(), t->name);
    std::vector<uint8_t> res;
    if (L.version == 2) {
        res.resize(L.w1r[expert]->bytes);
        if (!pread(f, L.w1r[expert]->offset, res.data(), res.size())) return 1;
    }
    const uint32_t R = m->rows, C = m->cols, V = C / vq::kVec;
    int dead = 0;
    double sum2 = 0;
    for (uint32_t r = 0; r < R; ++r) {
        uint16_t gh;
        std::memcpy(&gh, pay.data() + m->gain + 2ull * r, 2);
        const float g = f16(gh);
        if (g == 0.0f) { ++dead; continue; }
        double row2 = 0;
        for (uint32_t j = 0; j < V; ++j) {
            const uint64_t v = static_cast<uint64_t>(r) * V + j;   // vector index, row-major
            const uint8_t* lo = pay.data() + m->low12 + (v / 2) * 3;
            const uint32_t low = (v & 1) ? ((lo[1] >> 4) | (static_cast<uint32_t>(lo[2]) << 4)) : (lo[0] | (static_cast<uint32_t>(lo[1] & 15) << 8));
            const uint32_t hi = (pay[m->high1 + v / 8] >> (v % 8)) & 1;
            const uint32_t idx = low | (hi << 12);
            if (idx >= vq::kBookRows) { std::fprintf(stderr, "index %u\n", idx); return 1; }
            const uint32_t i2 = res.empty() ? 0 : res[128 + v];
            for (int d = 0; d < vq::kVec; ++d) {
                float w = e4m3(book[idx * 8 + d]);
                if (!res.empty()) w += e4m3(rbook[i2 * 8 + d]);
                w *= g;
                row2 += static_cast<double>(w) * w;
            }
        }
        sum2 += row2;
        if (r < 3) std::printf("  expert %d w1 row %u: gain %.6g, |row| %.6g\n", expert, r, g, std::sqrt(row2));
    }
    std::printf("  expert %d w1: %d dead rows of %u, rms %.6g\n", expert, dead, R, std::sqrt(sum2 / (static_cast<double>(R) * C)));
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    int expert = 0;
    std::vector<const char*> parts;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--expert") && i + 1 < argc) expert = std::atoi(argv[++i]);
        else parts.push_back(argv[i]);
    }
    if (parts.empty() || expert < 0 || expert >= kExperts) {
        std::fprintf(stderr, "usage: nano_vq_check <part.gguf>... [--expert E]\n");
        return 2;
    }
    int rc = 0;
    for (const char* p : parts) rc |= check(p, expert);
    return rc;
}
