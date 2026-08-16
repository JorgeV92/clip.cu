#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

namespace clipcu {

class Error : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

enum class DType : std::uint32_t {
    F32 = 1,
    I32 = 2,
    I64 = 3,
};

inline const char* dtype_name(DType dtype) {
    switch (dtype) {
        case DType::F32: return "f32";
        case DType::I32: return "i32";
        case DType::I64: return "i64";
    }
    return "unknown";
}

} // namespace clipcu
