#include "clipcu/checkpoint.hpp"
#include "clipcu/model.hpp"

#include <iostream>

int main(int argc, char** argv) {
    try {
        if (argc == 1) {
            clipcu::ClipModel model(clipcu::ModelConfig{});
            std::cout << model.summary();
            std::cout << "\nStage 0 scaffold: pass a checkpoint path after Stage 2 is implemented.\n";
            return 0;
        }

        const auto index = clipcu::inspect_checkpoint(argv[1]);
        clipcu::ClipModel model(index.config);
        std::cout << model.summary();
        std::cout << "checkpoint version: " << index.version << '\n';
        std::cout << "tensor count: " << index.tensors.size() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "clipcu_info: " << e.what() << '\n';
        return 1;
    }
}
