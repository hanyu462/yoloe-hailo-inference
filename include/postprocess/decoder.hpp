#pragma once

#include "inference/hef_output.hpp"
#include "postprocess/detections.hpp"
#include "postprocess/text_prompt.hpp"

#include <array>
#include <vector>

namespace yoloe {

struct DecoderConfig {
    float score_threshold = 0.25f;  // keep boxes whose best class probability is above this
    float iou_threshold   = 0.7f;   // NMS: drop a box overlapping a better one of the same class by more
    float mask_threshold  = 0.5f;   // mask probability above this = object
    int   max_detections  = 100;
};

// Everything below the HEF, as plain computation (no thread, no device):
//   1. class probabilities   embedding . text embedding, scale, bias, sigmoid
//   2. boxes                 head box output -> pixels of the original frame
//   3. NMS                   per class
//   4. masks                 mask coefficients . prototypes, cut to the box
// The embedding is used in its quantized form: the text embedding, the head
// scale / bias and the dequantization are folded into one weight matrix per
// level, so a cell costs one uint8-to-float conversion and one dot product
// per class.
class Decoder {
public:
    Decoder(const HeadConstants& head, const TextPrompt& prompt, const DecoderConfig& config);

    // Fills `out->items` (and mask_stride); the frame fields are left to the caller.
    void decode(const HefOutput& hef, Detections* out);

private:
    struct LevelWeights {
        float qp_scale = 0.0f, qp_zp = 0.0f;  // of the embedding they were folded for
        std::vector<float> weight;            // classes x kEmbedChannels
        std::vector<float> bias;              // classes
    };
    void fold(int level, const Tensor& embedding);

    HeadConstants head_;
    TextPrompt    prompt_;
    DecoderConfig config_;
    std::array<LevelWeights, kNumLevels> weights_;
};

} // namespace yoloe
