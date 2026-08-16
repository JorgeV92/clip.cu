#pragma once

#include <cstddef>

namespace clipcu::cuda {

void launch_add_f32(const float* a, const float* b, float* out, std::size_t n, void* stream);
void launch_quickgelu_f32(const float* x, float* out, std::size_t n, void* stream);
void launch_l2_normalize_f32(const float* x, float* out, int rows, int cols, void* stream);
void launch_layernorm_f32(const float* x, const float* weight, const float* bias,
                          float* out, int rows, int cols, float eps, void* stream);

} // namespace clipcu::cuda
