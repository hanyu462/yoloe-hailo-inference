#include "postprocess/decoder.hpp"

#include <algorithm>
#include <cmath>

namespace yoloe {

namespace {

constexpr int kDflBins = 16;  // v8 / v11: each box side is a distribution over 16 bins

struct Candidate {
    int   level = 0;
    int   cell  = 0;  // y * width + x
    int   class_id = 0;
    float logit = 0.0f;
    float x1 = 0.0f, y1 = 0.0f, x2 = 0.0f, y2 = 0.0f;  // model-input pixels
};

float logit_of(float probability) { return std::log(probability / (1.0f - probability)); }
float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

float dequantize(const Tensor& t, std::uint8_t q) { return (static_cast<float>(q) - t.qp_zp) * t.qp_scale; }

// Distances from the cell center to the left / top / right / bottom side, in cells.
void box_distances(const Tensor& box, int cell, float* ltrb) {
    const std::uint8_t* q = box.data.data() + static_cast<size_t>(cell) * box.channels;
    if (box.channels == 4) {
        for (int side = 0; side < 4; ++side) ltrb[side] = dequantize(box, q[side]);
        return;
    }
    // DFL: softmax over the bins of a side, then the expected bin index.
    for (int side = 0; side < 4; ++side) {
        float value[kDflBins];
        float peak = -1e30f;
        for (int bin = 0; bin < kDflBins; ++bin) {
            value[bin] = dequantize(box, q[side * kDflBins + bin]);
            peak = std::max(peak, value[bin]);
        }
        float sum = 0.0f, expected = 0.0f;
        for (int bin = 0; bin < kDflBins; ++bin) {
            const float e = std::exp(value[bin] - peak);
            sum += e;
            expected += e * bin;
        }
        ltrb[side] = expected / sum;
    }
}

float iou(const Candidate& a, const Candidate& b) {
    const float w = std::min(a.x2, b.x2) - std::max(a.x1, b.x1);
    const float h = std::min(a.y2, b.y2) - std::max(a.y1, b.y1);
    if (w <= 0.0f || h <= 0.0f) return 0.0f;
    const float inter = w * h;
    return inter / ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter);
}

}  // namespace

Decoder::Decoder(const HeadConstants& head, const TextPrompt& prompt, const DecoderConfig& config)
    : head_(head), prompt_(prompt), config_(config) {}

// logit = dot(E, P) * scale + bias with E[c] = (q[c] - zp) * qs
//       = sum_c q[c] * (scale * qs * P[c])  +  (bias - scale * qs * zp * sum_c P[c])
void Decoder::fold(int level, const Tensor& embedding) {
    LevelWeights& w = weights_[level];
    if (!w.weight.empty() && w.qp_scale == embedding.qp_scale && w.qp_zp == embedding.qp_zp) return;
    w.qp_scale = embedding.qp_scale;
    w.qp_zp    = embedding.qp_zp;
    const int classes = prompt_.num_classes();
    const float k = head_.scale[level] * embedding.qp_scale;
    w.weight.resize(static_cast<size_t>(classes) * kEmbedChannels);
    w.bias.resize(classes);
    for (int c = 0; c < classes; ++c) {
        const float* p = prompt_.cls_pe.data() + static_cast<size_t>(c) * kEmbedChannels;
        float sum = 0.0f;
        for (int i = 0; i < kEmbedChannels; ++i) {
            w.weight[static_cast<size_t>(c) * kEmbedChannels + i] = k * p[i];
            sum += p[i];
        }
        w.bias[c] = head_.bias[level] - k * embedding.qp_zp * sum;
    }
}

void Decoder::decode(const HefOutput& hef, Detections* out) {
    out->items.clear();
    out->mask_stride = kProtoStride;
    const int classes = prompt_.num_classes();
    const float min_logit = logit_of(config_.score_threshold);

    // 1. class probabilities: the best class of every cell, kept if above the threshold
    std::vector<Candidate> candidates;
    float cell_values[kEmbedChannels];
    for (int level = 0; level < kNumLevels; ++level) {
        const Tensor& embedding = hef.levels[level].embedding;
        fold(level, embedding);
        const LevelWeights& w = weights_[level];
        const int cells = embedding.height * embedding.width;
        const std::uint8_t* q = embedding.data.data();
        for (int cell = 0; cell < cells; ++cell, q += kEmbedChannels) {
            for (int i = 0; i < kEmbedChannels; ++i) cell_values[i] = static_cast<float>(q[i]);
            int best = -1;
            float best_logit = min_logit;
            for (int c = 0; c < classes; ++c) {
                const float* weight = w.weight.data() + static_cast<size_t>(c) * kEmbedChannels;
                float sum = w.bias[c];
                for (int i = 0; i < kEmbedChannels; ++i) sum += cell_values[i] * weight[i];
                if (sum > best_logit) {
                    best_logit = sum;
                    best = c;
                }
            }
            if (best >= 0) {
                Candidate candidate;
                candidate.level    = level;
                candidate.cell     = cell;
                candidate.class_id = best;
                candidate.logit    = best_logit;
                candidates.push_back(candidate);
            }
        }
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate& a, const Candidate& b) { return a.logit > b.logit; });

    // 2. boxes, in model-input pixels
    for (Candidate& c : candidates) {
        const HeadLevel& level = hef.levels[c.level];
        float ltrb[4];
        box_distances(level.box, c.cell, ltrb);
        const float cx = static_cast<float>(c.cell % level.box.width) + 0.5f;
        const float cy = static_cast<float>(c.cell / level.box.width) + 0.5f;
        c.x1 = (cx - ltrb[0]) * level.stride;
        c.y1 = (cy - ltrb[1]) * level.stride;
        c.x2 = (cx + ltrb[2]) * level.stride;
        c.y2 = (cy + ltrb[3]) * level.stride;
    }

    // 3. NMS per class (candidates are already sorted by score)
    std::vector<const Candidate*> kept;
    for (const Candidate& c : candidates) {
        if (static_cast<int>(kept.size()) >= config_.max_detections) break;
        bool suppressed = false;
        for (const Candidate* k : kept) {
            if (k->class_id == c.class_id && iou(*k, c) > config_.iou_threshold) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) kept.push_back(&c);
    }

    // 4. to the original frame, and masks
    const float input_size = static_cast<float>(hef.levels[0].box.width * hef.levels[0].stride);
    const float mask_logit = logit_of(config_.mask_threshold);
    const LetterboxInfo& lb = hef.letterbox;
    out->items.reserve(kept.size());
    for (const Candidate* c : kept) {
        Detection d;
        d.class_id = c->class_id;
        d.score    = sigmoid(c->logit);
        const float x1 = std::clamp(c->x1, 0.0f, input_size), y1 = std::clamp(c->y1, 0.0f, input_size);
        const float x2 = std::clamp(c->x2, 0.0f, input_size), y2 = std::clamp(c->y2, 0.0f, input_size);
        d.x1 = std::clamp((x1 - lb.pad_x) / lb.scale, 0.0f, static_cast<float>(hef.image_width));
        d.y1 = std::clamp((y1 - lb.pad_y) / lb.scale, 0.0f, static_cast<float>(hef.image_height));
        d.x2 = std::clamp((x2 - lb.pad_x) / lb.scale, 0.0f, static_cast<float>(hef.image_width));
        d.y2 = std::clamp((y2 - lb.pad_y) / lb.scale, 0.0f, static_cast<float>(hef.image_height));

        if (hef.has_masks()) {
            const Tensor& proto = hef.proto;
            const Tensor& coeff = hef.levels[c->level].mask_coeff;
            // mask value = sum_j coeff[j] * proto[j], with both dequantized;
            // the prototype's dequantization is folded into the coefficients.
            float folded[kMaskChannels];
            float offset = 0.0f;
            const std::uint8_t* qc = coeff.data.data() + static_cast<size_t>(c->cell) * kMaskChannels;
            for (int j = 0; j < kMaskChannels; ++j) {
                const float value = dequantize(coeff, qc[j]);
                folded[j] = value * proto.qp_scale;
                offset -= value * proto.qp_scale * proto.qp_zp;
            }
            d.mask_x = std::clamp(static_cast<int>(std::floor(x1 / kProtoStride)), 0, proto.width - 1);
            d.mask_y = std::clamp(static_cast<int>(std::floor(y1 / kProtoStride)), 0, proto.height - 1);
            const int right  = std::clamp(static_cast<int>(std::ceil(x2 / kProtoStride)), d.mask_x + 1, proto.width);
            const int bottom = std::clamp(static_cast<int>(std::ceil(y2 / kProtoStride)), d.mask_y + 1, proto.height);
            d.mask_width  = right - d.mask_x;
            d.mask_height = bottom - d.mask_y;
            d.mask.resize(static_cast<size_t>(d.mask_width) * d.mask_height);
            for (int v = 0; v < d.mask_height; ++v) {
                const std::uint8_t* qp = proto.data.data() +
                    (static_cast<size_t>(d.mask_y + v) * proto.width + d.mask_x) * kMaskChannels;
                for (int u = 0; u < d.mask_width; ++u, qp += kMaskChannels) {
                    float sum = offset;
                    for (int j = 0; j < kMaskChannels; ++j) sum += folded[j] * static_cast<float>(qp[j]);
                    d.mask[static_cast<size_t>(v) * d.mask_width + u] = sum > mask_logit ? 255 : 0;
                }
            }
        }
        out->items.push_back(std::move(d));
    }
}

} // namespace yoloe
