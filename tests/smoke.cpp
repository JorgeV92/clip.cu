#include "clipcu/model.hpp"
#include "clipcu/tensor.hpp"

#include <cstdint>
#include <iostream>
#include <limits>
#include <string>

int main() {
    const auto expect_error = [](auto&& operation, const char* label) {
        try {
            operation();
        } catch (const clipcu::Error&) {
            return true;
        }
        std::cerr << "clipcu smoke: expected error for " << label << '\n';
        return false;
    };

    clipcu::TensorDesc x{"x", clipcu::DType::F32, {2, 3, 4}};
    if (x.element_count() != 24) {
        std::cerr << "clipcu smoke: unexpected tensor element count\n";
        return 1;
    }
    if (x.byte_count() != 96) {
        std::cerr << "clipcu smoke: unexpected tensor byte count\n";
        return 1;
    }

    const clipcu::TensorDesc scalar{"scalar", clipcu::DType::F32, {}};
    if (scalar.element_count() != 1 || scalar.byte_count() != 4) {
        std::cerr << "clipcu smoke: rank-zero tensor must contain one scalar\n";
        return 1;
    }

    const clipcu::TensorDesc empty{"empty", clipcu::DType::F32, {2, 0, 3}};
    if (empty.element_count() != 0 || empty.byte_count() != 0) {
        std::cerr << "clipcu smoke: zero-sized tensor must contain no elements\n";
        return 1;
    }

    const auto max_dim = std::numeric_limits<std::int64_t>::max();
    if (!expect_error(
            [] { (void)clipcu::TensorDesc{"negative", clipcu::DType::F32, {-1}}.element_count(); },
            "negative tensor dimension") ||
        !expect_error(
            [] {
                (void)clipcu::TensorDesc{"elements", clipcu::DType::F32, {max_dim, 3}}
                    .element_count();
            },
            "tensor element-count overflow") ||
        !expect_error(
            [] {
                (void)clipcu::TensorDesc{"bytes", clipcu::DType::I64, {max_dim}}.byte_count();
            },
            "tensor byte-count overflow") ||
        !expect_error(
            [] {
                (void)clipcu::TensorDesc{"dtype", static_cast<clipcu::DType>(999), {1}}
                    .element_size();
            },
            "unsupported dtype")) {
        return 1;
    }

    clipcu::ClipModel model(clipcu::ModelConfig{});
    const auto text = model.summary();
    if (text.find("clip.cu model") == std::string::npos) {
        std::cerr << "clipcu smoke: model summary is missing its heading\n";
        return 1;
    }

    bool checkpoint_is_deferred = false;
    try {
        (void)clipcu::inspect_checkpoint("stage0-unused-checkpoint.bin");
    } catch (const clipcu::Error& error) {
        checkpoint_is_deferred = std::string(error.what()).find("Stage 2") != std::string::npos;
    }
    if (!checkpoint_is_deferred) {
        std::cerr << "clipcu smoke: checkpoint inspection must remain deferred to Stage 2\n";
        return 1;
    }

    std::cout << "clipcu smoke: ok\n";
    return 0;
}
