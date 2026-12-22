#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <vector>

#include "src/nano/dims.h"
#include "src/nano/kernels.h"

int main() {
    constexpr int rows = 2;
    constexpr int target = 1;
    constexpr size_t row_values = static_cast<size_t>(fp4::nano::kStreams) * fp4::nano::kDim;
    constexpr size_t all_values = rows * row_values;
    uint16_t* device_streams = nullptr;
    uint16_t* device_embedding = nullptr;
    fp4::nano::k::VisionSplice* device_splice = nullptr;
    auto cleanup = [&] {
        if (device_splice) cudaFree(device_splice);
        if (device_embedding) cudaFree(device_embedding);
        if (device_streams) cudaFree(device_streams);
    };
    if (cudaMalloc(&device_streams, all_values * sizeof(uint16_t)) != cudaSuccess ||
        cudaMalloc(&device_embedding, fp4::nano::kDim * sizeof(uint16_t)) != cudaSuccess ||
        cudaMalloc(&device_splice, sizeof(fp4::nano::k::VisionSplice)) != cudaSuccess) {
        cleanup();
        std::fprintf(stderr, "vision splice: allocation failed\n");
        return 1;
    }

    std::vector<uint16_t> initial(all_values, 0x3f80), embedding(fp4::nano::kDim), result(all_values);
    for (int i = 0; i < fp4::nano::kDim; ++i) embedding[static_cast<size_t>(i)] = static_cast<uint16_t>(i * 17 + 9);
    const fp4::nano::k::VisionSplice splice{target, device_embedding};
    cudaStream_t stream = nullptr;
    cudaError_t status = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (status == cudaSuccess) status = cudaMemcpyAsync(device_streams, initial.data(), initial.size() * sizeof(uint16_t),
                                                        cudaMemcpyHostToDevice, stream);
    if (status == cudaSuccess) status = cudaMemcpyAsync(device_embedding, embedding.data(), embedding.size() * sizeof(uint16_t),
                                                        cudaMemcpyHostToDevice, stream);
    if (status == cudaSuccess) status = cudaMemcpyAsync(device_splice, &splice, sizeof(splice), cudaMemcpyHostToDevice, stream);
    if (status == cudaSuccess) status = fp4::nano::k::splice_vision(device_streams, device_splice, 1, stream);
    if (status == cudaSuccess) status = cudaMemcpyAsync(result.data(), device_streams, result.size() * sizeof(uint16_t),
                                                        cudaMemcpyDeviceToHost, stream);
    if (status == cudaSuccess) status = cudaStreamSynchronize(stream);
    if (stream) cudaStreamDestroy(stream);
    cleanup();
    if (status != cudaSuccess) {
        std::fprintf(stderr, "vision splice: %s\n", cudaGetErrorString(status));
        return 1;
    }
    bool ok = true;
    for (size_t i = 0; i < row_values; ++i) ok = ok && result[i] == 0x3f80;
    for (int s = 0; s < fp4::nano::kStreams; ++s)
        for (int i = 0; i < fp4::nano::kDim; ++i)
            ok = ok && result[target * row_values + static_cast<size_t>(s) * fp4::nano::kDim + i] == embedding[i];
    std::printf("vision splice: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
