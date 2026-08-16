#include "clipcu/checkpoint.hpp"

namespace clipcu {

CheckpointIndex inspect_checkpoint(const std::filesystem::path& path) {
    throw Error("checkpoint inspection is not implemented until Stage 2: " + path.string());
}

} // namespace clipcu
