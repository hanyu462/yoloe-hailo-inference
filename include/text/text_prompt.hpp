#pragma once

#include "inference/hef_output.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace yoloe {

// The classes to detect, ready for the post-processing: one name per class
// and its text embedding (cls_pe: text encoder + text adapter output,
// L2-normalized), kEmbedChannels floats per class.
struct TextPrompt {
    std::uint64_t sequence = 0;       // of the ClassNames it was computed from
    std::vector<std::string> names;
    std::vector<float>       cls_pe;  // names.size() x kEmbedChannels

    int num_classes() const { return static_cast<int>(names.size()); }
};

} // namespace yoloe
