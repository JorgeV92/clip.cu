#include "clipcu/model.hpp"

#include <sstream>

namespace clipcu {

ClipModel::ClipModel(ModelConfig config) : config_(config) {}

std::string ClipModel::summary() const {
    std::ostringstream out;
    out << "clip.cu model\n"
        << "  image_resolution: " << config_.image_resolution << '\n'
        << "  patch_size: " << config_.vision_patch_size << '\n'
        << "  vision_width/layers/heads: " << config_.vision_width << '/'
        << config_.vision_layers << '/' << config_.vision_heads << '\n'
        << "  context_length: " << config_.context_length << '\n'
        << "  text_width/layers/heads: " << config_.text_width << '/'
        << config_.text_layers << '/' << config_.text_heads << '\n'
        << "  embed_dim: " << config_.embed_dim << '\n';
    return out.str();
}

} // namespace clipcu
