// clip.cu
//
// Intentionally small CUDA configuration smoke driver.
// Later stages will grow this into readable model orchestration after each
// dependency has an independently verified implementation.
//
// Production kernels live in cuda/. Experimental kernel versions live in dev/cuda/.

#include "cuda/common.cuh"

#include <cuda_runtime.h>

#include <cstdio>

int main() {
    constexpr int device = 0;
    CLIPCU_CUDA_CHECK(cudaSetDevice(device));

    cudaDeviceProp properties{};
    CLIPCU_CUDA_CHECK(cudaGetDeviceProperties(&properties, device));

    std::printf("clip.cu CUDA configuration smoke\n");
    std::printf("GPU: %s\n", properties.name);
    std::printf("Model inference is not implemented in Stage 0.\n");
    return 0;
}
