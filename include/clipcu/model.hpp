#pragma once

#include "clipcu/checkpoint.hpp"

#include <filesystem>
#include <string>

namespace clipcu {

class ClipModel {
public:
    explicit ClipModel(ModelConfig config);

    [[nodiscard]] const ModelConfig& config() const noexcept { return config_; }
    [[nodiscard]] std::string summary() const;

private:
    ModelConfig config_;
};

} // namespace clipcu
