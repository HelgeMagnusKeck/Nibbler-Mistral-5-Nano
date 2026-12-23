// argmax_p_test.cpp - nano_argmax_p_test: k::argmax_p (src/nano/kernels.h, the MTP drafts' probability for the draft
// depth policy, lever 56) against k::argmax and a host softmax in double: the same index on every row (random rows,
// ties, flat rows, -inf entries), the probability of that index within 1e-4 relative. No model; a second or two.
// Run: pwsh -File tools\gpu.ps1 build\<name>\bin\nano_argmax_p_test.exe
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "src/nano/kernels.h"

namespace {

int fails = 0;
void check(bool ok, const char* what, int V, int n) {
    std::printf("%s %s (V %d, %d rows)\n", ok ? "PASS" : "FAIL", what, V, n);
    if (!ok) ++fails;
}

// rows of V logits: random normal with a few peaked rows, then the special rows the engine could meet
std::vector<float> make_rows(int V, int n, std::mt19937& rng) {
    std::normal_distribution<float> g(0.f, 3.f);
    std::vector<float> l(static_cast<size_t>(V) * static_cast<size_t>(n));
    for (auto& v : l) v = g(rng);
    for (int r = 0; r < n; ++r) {
        float* row = l.data() + static_cast<size_t>(r) * static_cast<size_t>(V);
        switch (r % 8) {
        case 1: row[rng() % V] = 40.f; break;                                 // p close to 1
        case 2: row[V / 3] = 30.f, row[V / 3 + 257] = 30.f; break;            // a tie: the lower index
        case 3: for (int i = 0; i < V; ++i) row[i] = 1.f; break;              // flat: index 0, p = 1 / V
        case 4: for (int i = 0; i < V; i += 2) row[i] = -INFINITY; break;     // -inf entries
        case 5: for (int i = 0; i < V; ++i) row[i] = -INFINITY; row[V - 1] = 2.f; break;   // one finite value
        case 6: row[V - 1] = 25.f, row[V - 2] = 25.f; break;                  // a tie at the end
        default: break;
        }
    }
    return l;
}

}  // namespace

int main() {
    using namespace fp4::nano;
    std::mt19937 rng(56);
    cudaStream_t s = nullptr;
    if (cudaStreamCreate(&s) != cudaSuccess) return std::printf("FAIL no CUDA stream\n"), 1;
    for (int V : {32768, 131072}) {
        for (int n : {1, 8, 64}) {
            const std::vector<float> l = make_rows(V, n, rng);
            float* dl = nullptr;
            int32_t *da = nullptr, *dp_idx = nullptr;
            float* dp = nullptr;
            const size_t bytes = l.size() * sizeof(float);
            if (cudaMalloc(&dl, bytes) != cudaSuccess || cudaMalloc(&da, n * 4) != cudaSuccess || cudaMalloc(&dp_idx, n * 4) != cudaSuccess ||
                cudaMalloc(&dp, n * 4) != cudaSuccess || cudaMemcpy(dl, l.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess)
                return std::printf("FAIL CUDA memory\n"), 1;
            if (k::argmax(dl, V, n, V, da, s) != cudaSuccess || k::argmax_p(dl, V, n, V, dp_idx, dp, s) != cudaSuccess ||
                cudaStreamSynchronize(s) != cudaSuccess)
                return std::printf("FAIL launch: %s\n", cudaGetErrorString(cudaGetLastError())), 1;
            std::vector<int32_t> a(static_cast<size_t>(n)), ap(static_cast<size_t>(n));
            std::vector<float> p(static_cast<size_t>(n));
            cudaMemcpy(a.data(), da, n * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(ap.data(), dp_idx, n * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(p.data(), dp, n * 4, cudaMemcpyDeviceToHost);
            bool same = true, host_idx = true, prob_ok = true;
            double worst = 0;
            for (int r = 0; r < n; ++r) {
                const float* row = l.data() + static_cast<size_t>(r) * static_cast<size_t>(V);
                int bi = 0;
                for (int i = 1; i < V; ++i)
                    if (row[i] > row[bi]) bi = i;
                double sum = 0;
                for (int i = 0; i < V; ++i) sum += std::isinf(row[i]) ? 0.0 : std::exp(static_cast<double>(row[i]) - row[bi]);
                const double ref = 1.0 / sum, rel = std::fabs(p[static_cast<size_t>(r)] - ref) / ref;
                worst = std::max(worst, rel);
                same = same && a[static_cast<size_t>(r)] == ap[static_cast<size_t>(r)];
                host_idx = host_idx && ap[static_cast<size_t>(r)] == bi;
                prob_ok = prob_ok && rel < 1e-4;
            }
            check(same, "argmax_p's index is argmax's", V, n);
            check(host_idx, "the index is the host's (first of equal values)", V, n);
            std::printf("  worst relative error of the probability: %.2e\n", worst);
            check(prob_ok, "the probability is the host softmax's within 1e-4", V, n);
            cudaFree(dl), cudaFree(da), cudaFree(dp_idx), cudaFree(dp);
        }
    }
    cudaStreamDestroy(s);
    std::printf("%s\n", fails == 0 ? "PASS all" : "FAIL");
    return fails == 0 ? 0 : 1;
}
