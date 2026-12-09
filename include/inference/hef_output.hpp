#pragma once

#include "inference/letterbox.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace yoloe {

constexpr int kNumLevels    = 3;
constexpr std::array<int, kNumLevels> kStrides = {8, 16, 32};
constexpr int kEmbedChannels     = 512;  // region embedding, compared with the text embedding
constexpr int kMaskChannels      = 32;   // mask coefficients / prototypes
constexpr int kProtoStride       = 4;    // prototypes are at 1/4 of the model input

// One output of the HEF, still quantized: real value = (data[i] - qp_zp) * qp_scale.
// Layout is height x width x channels (NHWC), tightly packed.
struct Tensor {
    int   height   = 0;
    int   width    = 0;
    int   channels = 0;
    float qp_scale = 1.0f;
    float qp_zp    = 0.0f;

    std::vector<std::uint8_t> data;

    bool empty() const { return data.empty(); }
};

// The head branches at one resolution (cv2 / cv3 / cv5 of the original model).
struct HeadLevel {
    int    stride = 0;
    Tensor box;         // 4 channels (v26) or 4 * 16 (v8 / v11, a distribution per side)
    Tensor embedding;   // kEmbedChannels
    Tensor mask_coeff;  // kMaskChannels; empty for a detection-only HEF
};

// What the HEF outputs for one frame. The HEF ends inside the model head, at
// the last convolution of each branch: the rest of the head (comparing the
// embedding with the text embedding, decoding the boxes) and NMS / masks run
// on the CPU, from this.
struct HefOutput {
    std::uint64_t sequence = 0;  // of the ColorFrame it was computed from
    std::int64_t  stamp_ns = 0;  // capture time of that frame
    int image_width  = 0;        // size of that frame
    int image_height = 0;
    LetterboxInfo letterbox;

    double preprocess_ms = 0.0;  // letterbox
    double infer_ms      = 0.0;  // HEF on the Hailo device

    std::array<HeadLevel, kNumLevels> levels;  // stride 8, 16, 32
    Tensor proto;                              // kMaskChannels; empty for a detection-only HEF

    bool has_masks() const { return !proto.empty(); }
};

} // namespace yoloe
