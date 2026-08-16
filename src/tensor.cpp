#include "clipcu/tensor.hpp"

#include <cstdint>
#include <limits>

namespace clipcu {

std::size_t TensorDesc::element_count() const {
    std::size_t count = 1;
    for (const auto d : dims) {
        if (d < 0) throw Error("negative tensor dimension: " + name);
        const auto u64 = static_cast<std::uint64_t>(d);
        if (u64 > std::numeric_limits<std::size_t>::max()) {
            throw Error("tensor dimension does not fit host size type: " + name);
        }
        const auto u = static_cast<std::size_t>(u64);
        if (u != 0 && count > std::numeric_limits<std::size_t>::max() / u) {
            throw Error("tensor element count overflow: " + name);
        }
        count *= u;
    }
    return count;
}

std::size_t TensorDesc::element_size() const {
    switch (dtype) {
        case DType::F32: return 4;
        case DType::I32: return 4;
        case DType::I64: return 8;
    }
    throw Error("unsupported dtype");
}

std::size_t TensorDesc::byte_count() const {
    const auto count = element_count();
    const auto size = element_size();
    if (count != 0 && size > std::numeric_limits<std::size_t>::max() / count) {
        throw Error("tensor byte count overflow: " + name);
    }
    return count * size;
}

} // namespace clipcu
