#pragma once

#include "clipcu/common.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace clipcu {

struct TensorDesc {
    std::string name;
    DType dtype{DType::F32};
    std::vector<std::int64_t> dims;

    [[nodiscard]] std::size_t element_count() const;
    [[nodiscard]] std::size_t element_size() const;
    [[nodiscard]] std::size_t byte_count() const;
};

} // namespace clipcu
