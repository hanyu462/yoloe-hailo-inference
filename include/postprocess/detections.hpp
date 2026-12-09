#pragma once

#include "inference/letterbox.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace yoloe {

struct Detection {
    // Box in pixels of the original color frame.
    float x1 = 0.0f, y1 = 0.0f, x2 = 0.0f, y2 = 0.0f;
    float score = 0.0f;  // class probability, 0..1
    int   class_id = 0;  // index into the text prompt's class names

    // Instance mask, only for a segmentation HEF: 255 = object, 0 = background.
    // It covers the box only and is at the resolution of the mask prototypes:
    // mask pixel (u, v) is the square of model-input pixels starting at
    // ((mask_x + u) * mask_stride, (mask_y + v) * mask_stride).
    int mask_x = 0, mask_y = 0, mask_width = 0, mask_height = 0;
    std::vector<std::uint8_t> mask;  // mask_height x mask_width
};

// Final result for one frame.
struct Detections {
    std::uint64_t sequence = 0;  // of the ColorFrame it was computed from
    std::int64_t  stamp_ns = 0;  // capture time of that frame
    int image_width  = 0;
    int image_height = 0;
    LetterboxInfo letterbox;     // maps model-input pixels (masks) to the frame
    int mask_stride = 4;         // model-input pixels per mask pixel

    double preprocess_ms  = 0.0;  // letterbox
    double infer_ms       = 0.0;  // HEF on the Hailo device
    double postprocess_ms = 0.0;  // everything below the HEF, on the CPU

    // The text prompt these were computed with; index = Detection::class_id.
    std::vector<std::string> class_names;

    std::vector<Detection> items;  // sorted by score, highest first
};

} // namespace yoloe
