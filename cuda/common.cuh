#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

#define CLIPCU_CUDA_CHECK(expr) do { \
    const cudaError_t _err = (expr); \
    if (_err != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_err)); \
        std::abort(); \
    } \
} while (0)

#define CLIPCU_CUBLAS_CHECK(expr) do { \
    const cublasStatus_t _st = (expr); \
    if (_st != CUBLAS_STATUS_SUCCESS) { \
        std::fprintf(stderr, "cuBLAS error %s:%d: status=%d\n", __FILE__, __LINE__, static_cast<int>(_st)); \
        std::abort(); \
    } \
} while (0)
