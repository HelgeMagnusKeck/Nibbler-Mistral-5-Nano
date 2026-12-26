// cudaGraphExecUpdate and cluster sizes. On driver 580.196.07 (DGX Spark) the call returns success for a graph whose
// kernel nodes changed their cluster dimension, and the exec goes on with the old one: 2 -> 4 runs clusters of 2, and
// 4 -> none loses blocks. src/nano/forward.cpp therefore updates an exec only when every node's cluster is the same
// (cluster_shape) and builds it anew otherwise. This test runs one small graph through a row of cluster sizes:
//   graph_update_tests          with that rule: every launch must be right (exit code 0)
//   graph_update_tests --plain  without it: reports what this driver does (always exit code 0)
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr int kNodes = 20, kWords = 8;   // out[node]: blocks that ran, grid, cluster size, tag

void check(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("%s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
}
#define CHECK(x) check((x), #x)

__global__ void probe(int* out, int tag) {
    if (threadIdx.x) return;
    atomicAdd(out, 1);
    atomicMax(out + 1, static_cast<int>(gridDim.x));
    atomicMax(out + 2, static_cast<int>(__clusterSizeInBlocks()));
    atomicMax(out + 3, tag);
}

cudaGraph_t capture(cudaStream_t st, int* out, int grid, int cluster, bool pdl) {
    CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < kNodes; ++i) {
        cudaLaunchAttribute a[2]{};
        int n = 0;
        if (cluster) {
            a[n].id = cudaLaunchAttributeClusterDimension;
            a[n].val.clusterDim.x = static_cast<unsigned>(cluster);
            a[n].val.clusterDim.y = a[n].val.clusterDim.z = 1;
            ++n;
        }
        if (pdl) {
            a[n].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            a[n].val.programmaticStreamSerializationAllowed = 1;
            ++n;
        }
        cudaLaunchConfig_t c{};
        c.gridDim = dim3(static_cast<unsigned>(grid));
        c.blockDim = dim3(64);
        c.stream = st;
        c.attrs = a;
        c.numAttrs = static_cast<unsigned>(n);
        CHECK(cudaLaunchKernelEx(&c, probe, out + kWords * i, 7 + i));
    }
    cudaGraph_t g;
    CHECK(cudaStreamEndCapture(st, &g));
    return g;
}

// As in src/nano/forward.cpp.
std::vector<uint32_t> cluster_shape(cudaGraph_t g) {
    size_t n = 0;
    CHECK(cudaGraphGetNodes(g, nullptr, &n));
    std::vector<cudaGraphNode_t> v(n);
    CHECK(cudaGraphGetNodes(g, v.data(), &n));
    std::vector<uint32_t> shape(n, 0);
    for (size_t i = 0; i < n; ++i) {
        cudaGraphNodeType type{};
        cudaLaunchAttributeValue a{};
        if (cudaGraphNodeGetType(v[i], &type) != cudaSuccess || type != cudaGraphNodeTypeKernel) continue;
        if (cudaGraphKernelNodeGetAttribute(v[i], cudaLaunchAttributeClusterDimension, &a) != cudaSuccess) continue;
        shape[i] = a.clusterDim.x | a.clusterDim.y << 8 | a.clusterDim.z << 16;
    }
    return shape;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const bool plain = argc > 1 && !std::strcmp(argv[1], "--plain");
    cudaStream_t st;
    CHECK(cudaStreamCreate(&st));
    int* out;
    CHECK(cudaMalloc(&out, kNodes * kWords * sizeof(int)));
    std::vector<int> v(kNodes * kWords);
    constexpr int kSteps[][2] = {{8, 2}, {8, 4}, {24, 8}, {8, 2}, {16, 2}, {6, 0}, {9, 0}, {16, 4}, {6, 0}};   // grid, cluster
    int wrong = 0, runs = 0;
    for (int pdl = 0; pdl < 2; ++pdl) {
        cudaGraphExec_t exec = nullptr;
        std::vector<uint32_t> last;
        for (const auto& [grid, cluster] : kSteps) {
            cudaGraph_t g = capture(st, out, grid, cluster, pdl != 0);
            const auto shape = cluster_shape(g);
            const char* how = "built";
            if (exec && !plain && shape != last) {
                CHECK(cudaGraphExecDestroy(exec));
                exec = nullptr, how = "rebuilt";
            }
            if (exec) {
                cudaGraphExecUpdateResultInfo info{};
                how = "updated";
                if (cudaGraphExecUpdate(exec, g, &info) != cudaSuccess) {
                    cudaGetLastError();
                    CHECK(cudaGraphExecDestroy(exec));
                    exec = nullptr, how = "refused, rebuilt";
                }
            }
            if (!exec) CHECK(cudaGraphInstantiate(&exec, g, 0));
            last = shape;
            CHECK(cudaGraphDestroy(g));
            CHECK(cudaMemset(out, 0, kNodes * kWords * sizeof(int)));
            CHECK(cudaGraphLaunch(exec, st));
            CHECK(cudaStreamSynchronize(st));
            CHECK(cudaMemcpy(v.data(), out, kNodes * kWords * sizeof(int), cudaMemcpyDeviceToHost));
            int bad = 0;
            for (int i = 0; i < kNodes; ++i) {
                const int* o = v.data() + kWords * i;
                bad += o[0] != grid || o[1] != grid || o[2] != (cluster ? cluster : 1) || o[3] != 7 + i;
            }
            ++runs, wrong += bad != 0;
            std::printf("%-5s pdl %d  %-16s grid %2d, cluster %d: %d blocks ran in clusters of %d\n", bad ? "WRONG" : "ok", pdl, how,
                        grid, cluster, v[0], v[2]);
        }
        CHECK(cudaGraphExecDestroy(exec));
    }
    std::printf("%s: %d of %d launches wrong\n", plain ? "this driver without the rule" : wrong ? "FAIL" : "PASS", wrong, runs);
    return !plain && wrong ? 1 : 0;
}
