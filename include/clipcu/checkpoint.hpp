#pragma once

#include "clipcu/tensor.hpp"

#include <cstdint>
#include <filesystem>
#include <vector>

namespace clipcu {

struct ModelConfig {
    std::uint32_t image_resolution{224};
    std::uint32_t vision_patch_size{32};
    std::uint32_t vision_width{768};
    std::uint32_t vision_layers{12};
    std::uint32_t vision_heads{12};
    std::uint32_t context_length{77};
    std::uint32_t vocab_size{0};
    std::uint32_t text_width{512};
    std::uint32_t text_layers{12};
    std::uint32_t text_heads{8};
    std::uint32_t embed_dim{512};
};

struct CheckpointIndex {
    std::uint32_t version{0};
    ModelConfig config;
    std::vector<TensorDesc> tensors;
};

CheckpointIndex inspect_checkpoint(const std::filesystem::path& path);

} // namespace clipcu
