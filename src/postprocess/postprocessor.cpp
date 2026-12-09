#include "postprocess/postprocessor.hpp"

#include <chrono>
#include <iostream>

namespace yoloe {

Postprocessor::Postprocessor() = default;
Postprocessor::~Postprocessor() { stop(); }

bool Postprocessor::start(const PostprocessorConfig& config, const LatestBuffer<HefOutput>& hef_output,
                          const LatestBuffer<TextPrompt>& text_prompt) {
    if (running_) return true;
    stop();
    config_      = config;
    hef_output_  = &hef_output;
    text_prompt_ = &text_prompt;
    if (!load_head_constants(config_.head_path, &head_)) return false;

    running_ = true;
    worker_  = std::thread(&Postprocessor::run, this);
    std::cout << "[Postprocessor] started\n";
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
    std::unique_ptr<Decoder> decoder;
    std::vector<std::string> class_names;
    uint64_t prompt_sequence = 0;

    while (running_) {
        const auto prompt = text_prompt_->GetData();
        if (prompt && prompt->num_classes() > 0 && (!decoder || prompt->sequence != prompt_sequence)) {
            decoder.reset(new Decoder(head_, *prompt, config_.decoder));
            class_names     = prompt->names;
            prompt_sequence = prompt->sequence;
            std::cout << "[Postprocessor] detecting " << class_names.size() << " classes:";
            for (const std::string& name : class_names) std::cout << " '" << name << "'";
            std::cout << "\n";
        }
        const auto hef = hef_output_->GetData();
        if (!decoder || !hef || (has_decoded && hef->sequence == last_sequence)) {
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
        result.class_names   = class_names;

        const auto t = std::chrono::steady_clock::now();
        decoder->decode(*hef, &result);
        result.postprocess_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
        detections.SetData(std::move(result));
    }
}

} // namespace yoloe
