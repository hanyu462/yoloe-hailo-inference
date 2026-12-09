#pragma once

#include "common/latest_buffer.hpp"
#include "inference/hef_output.hpp"
#include "postprocess/decoder.hpp"
#include "postprocess/detections.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>

namespace yoloe {

struct PostprocessorConfig {
    // Relative to the working directory: run from the repo root.
    std::string head_path    = "model/hef/yoloe-26s-head.txt";       // from yoloe-hailo-export
    std::string classes_path = "model/text/yoloe-26s-classes.txt";   // one class name per line
    std::string cls_pe_path  = "model/text/yoloe-26s-cls_pe.bin";    // their text embeddings

    DecoderConfig decoder;
};

// Post-processing (Thread). Owns a worker that takes the latest HefOutput,
// computes the part of the model below the HEF plus NMS and masks on the CPU
// (see Decoder), and writes the result to `detections`. Like the inference
// thread it reads its input buffer at its own pace and never blocks the writer.
class Postprocessor {
public:
    Postprocessor();
    ~Postprocessor();

    // `hef_output` must outlive this object (it is only read).
    bool start(const PostprocessorConfig& config, const LatestBuffer<HefOutput>& hef_output);
    void stop();

    // Class names of the loaded text prompt; index = Detection::class_id.
    const std::vector<std::string>& class_names() const { return class_names_; }

    LatestBuffer<Detections> detections;

private:
    void run();

    PostprocessorConfig            config_;
    const LatestBuffer<HefOutput>* hef_output_ = nullptr;
    std::unique_ptr<Decoder>       decoder_;
    std::vector<std::string>       class_names_;
    std::atomic<bool>              running_{false};
    std::thread                    worker_;
};

} // namespace yoloe
