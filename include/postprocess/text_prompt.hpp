#pragma once

#include "inference/hef_output.hpp"
#include "text/text_prompt.hpp"

#include <array>
#include <string>
#include <vector>

namespace yoloe {

// Per level (stride 8, 16, 32): the scale and bias of the class head, from
// <model>-head.txt written by yoloe-hailo-export. With E the embedding of a
// cell and P the text embedding of a class:
//   class probability = sigmoid(dot(E, P) * scale + bias)
struct HeadConstants {
    std::array<float, kNumLevels> scale{};
    std::array<float, kNumLevels> bias{};
};

// Text file, one line per level: `stride scale bias`.
bool load_head_constants(const std::string& path, HeadConstants* out);

// A text prompt computed beforehand, for runs without the text encoder.
// `classes_path`: text file, one class name per line.
// `cls_pe_path`: raw little-endian float32, classes x kEmbedChannels.
bool load_text_prompt(const std::string& classes_path, const std::string& cls_pe_path, TextPrompt* out);

} // namespace yoloe
