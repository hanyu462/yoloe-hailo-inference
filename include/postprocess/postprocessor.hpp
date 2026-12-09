#pragma once

#include "common/latest_buffer.hpp"
#include "inference/hef_output.hpp"
#include "postprocess/decoder.hpp"
#include "postprocess/detections.hpp"
#include "text/text_prompt.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>

namespace yoloe {

struct PostprocessorConfig {
    // Relative to the working directory: run from the repo root.
    std::string head_path = "model/hef/yoloe-26s-head.txt";  // from yoloe-hailo-export

    DecoderConfig decoder;
};

// Post-processing (Thread). Owns a worker that takes the latest HefOutput,
// computes the part of the model below the HEF plus NMS and masks on the CPU
// (see Decoder), and writes the result to `detections`. The classes come
// from `text_prompt`: when a new prompt is there, the next frame is decoded
// with it; until the first one arrives nothing is decoded. Like the inference
// thread it reads its input buffers at its own pace and never blocks a writer.
class Postprocessor {
public:
    Postprocessor();
    ~Postprocessor();

    // `hef_output` and `text_prompt` must outlive this object (they are only read).
    bool start(const PostprocessorConfig& config, const LatestBuffer<HefOutput>& hef_output,
               const LatestBuffer<TextPrompt>& text_prompt);
    void stop();

    LatestBuffer<Detections> detections;

private:
    void run();

    PostprocessorConfig            config_;
    const LatestBuffer<HefOutput>*  hef_output_  = nullptr;
    const LatestBuffer<TextPrompt>* text_prompt_ = nullptr;
    HeadConstants                   head_;
    std::atomic<bool>              running_{false};
    std::thread                    worker_;
};

} // namespace yoloe
