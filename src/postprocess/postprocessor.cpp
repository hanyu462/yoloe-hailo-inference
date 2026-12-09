#include "postprocess/postprocessor.hpp"

#include <chrono>
#include <iostream>

namespace yoloe {

Postprocessor::Postprocessor() = default;
Postprocessor::~Postprocessor() { stop(); }

bool Postprocessor::start(const PostprocessorConfig& config, const LatestBuffer<HefOutput>& hef_output) {
    if (running_) return true;
    stop();
    config_     = config;
    hef_output_ = &hef_output;

    HeadConstants head;
    TextPrompt prompt;
    if (!load_head_constants(config_.head_path, &head)) return false;
    if (!load_text_prompt(config_.classes_path, config_.cls_pe_path, &prompt)) return false;
    class_names_ = prompt.names;
    decoder_.reset(new Decoder(head, prompt, config_.decoder));

    running_ = true;
    worker_  = std::thread(&Postprocessor::run, this);
    std::cout << "[Postprocessor] started with " << class_names_.size() << " classes:";
    for (const std::string& name : class_names_) std::cout << " '" << name << "'";
    std::cout << "\n";
    return true;
}

void Postprocessor::stop() {
    running_ = false;
    if (worker_.joinable())
        worker_.join();
}

void Postprocessor::run() {
    bool has_decoded = false;
    uint64_t last_sequence = 0;

    while (running_) {
        const auto hef = hef_output_->GetData();
        if (!hef || (has_decoded && hef->sequence == last_sequence)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }
        has_decoded   = true;
        last_sequence = hef->sequence;

        Detections result;
        result.sequence      = hef->sequence;
        result.stamp_ns      = hef->stamp_ns;
        result.image_width   = hef->image_width;
        result.image_height  = hef->image_height;
        result.letterbox     = hef->letterbox;
        result.preprocess_ms = hef->preprocess_ms;
        result.infer_ms      = hef->infer_ms;

        const auto t = std::chrono::steady_clock::now();
        decoder_->decode(*hef, &result);
        result.postprocess_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
        detections.SetData(std::move(result));
    }
}

} // namespace yoloe
