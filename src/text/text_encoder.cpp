#include "text/text_encoder.hpp"

#include "text/clip_tokenizer.hpp"

#include <ATen/Parallel.h>
#include <torch/script.h>

#include <chrono>
#include <cstring>
#include <iostream>
#include <unordered_map>
#include <vector>

namespace yoloe {

struct TextEncoder::Models {
    ClipTokenizer      tokenizer;
    torch::jit::Module encoder;  // tokens int32 [n, 77] -> features [n, 512], L2-normalized
    torch::jit::Module adapter;  // raw_tpe [1, n, 512] -> cls_pe [1, n, 512]
    // Text encoder output per name: a name is encoded once.
    std::unordered_map<std::string, std::vector<float>> encoded;

    // Runs the text encoder for the names that are not in `encoded` yet.
    int encode_new(const std::vector<std::string>& names) {
        std::vector<std::string> fresh;
        std::vector<std::int32_t> tokens;
        for (const std::string& name : names) {
            if (encoded.count(name)) continue;
            const auto ids = tokenizer.encode(name);
            tokens.insert(tokens.end(), ids.begin(), ids.end());
            fresh.push_back(name);
        }
        if (fresh.empty()) return 0;
        const auto count = static_cast<std::int64_t>(fresh.size());
        const torch::Tensor input = torch::from_blob(tokens.data(), {count, ClipTokenizer::kContextLength}, torch::kInt32);
        const torch::Tensor features = encoder.forward({input}).toTensor().to(torch::kFloat32).contiguous();
        for (std::int64_t i = 0; i < count; ++i) {
            const float* row = features.data_ptr<float>() + i * kEmbedChannels;
            encoded[fresh[i]].assign(row, row + kEmbedChannels);
        }
        return static_cast<int>(count);
    }

    std::vector<float> adapt(const std::vector<std::string>& names) {
        std::vector<float> raw;
        for (const std::string& name : names) {
            const std::vector<float>& row = encoded.at(name);
            raw.insert(raw.end(), row.begin(), row.end());
        }
        const auto count = static_cast<std::int64_t>(names.size());
        const torch::Tensor input = torch::from_blob(raw.data(), {1, count, kEmbedChannels}, torch::kFloat32);
        const torch::Tensor output = adapter.forward({input}).toTensor().to(torch::kFloat32).contiguous();
        const float* data = output.data_ptr<float>();
        return std::vector<float>(data, data + count * kEmbedChannels);
    }
};

TextEncoder::TextEncoder() = default;
TextEncoder::~TextEncoder() { stop(); }

bool TextEncoder::start(const TextEncoderConfig& config, const LatestBuffer<ClassNames>& class_names) {
    if (running_) return true;
    stop();
    config_      = config;
    class_names_ = &class_names;

    std::cout << "[TextEncoder] loading " << config_.encoder_path << "\n";
    auto models = std::make_unique<Models>();
    if (!models->tokenizer.load(config_.merges_path)) return false;
    try {
        at::set_num_threads(config_.num_threads);
        models->encoder = torch::jit::load(config_.encoder_path, torch::kCPU);
        models->adapter = torch::jit::load(config_.adapter_path, torch::kCPU);
        models->encoder.eval();
        models->adapter.eval();
    } catch (const std::exception& e) {
        std::cerr << "[TextEncoder] cannot load the text models: " << e.what() << "\n";
        return false;
    }
    models_ = std::move(models);

    running_ = true;
    worker_  = std::thread(&TextEncoder::run, this);
    std::cout << "[TextEncoder] started\n";
    return true;
}

void TextEncoder::stop() {
    running_ = false;
    if (worker_.joinable())
        worker_.join();
    models_.reset();
}

void TextEncoder::run() {
    // Both settings are per thread, so they are made here, in the worker.
    // Run the TorchScript graphs as they are: with the optimizing executor the
    // second run of the text encoder re-specializes the graph, which takes
    // minutes on the Raspberry Pi and looks like a hang.
    torch::jit::setGraphExecutorOptimize(false);
    const torch::InferenceMode no_grad;
    bool has_encoded = false;
    uint64_t last_sequence = 0;

    while (running_) {
        const auto names = class_names_->GetData();
        if (!names || names->names.empty() || (has_encoded && names->sequence == last_sequence)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(config_.poll_ms));
            continue;
        }
        has_encoded   = true;
        last_sequence = names->sequence;

        try {
            const auto t = std::chrono::steady_clock::now();
            const int fresh = models_->encode_new(names->names);
            TextPrompt prompt;
            prompt.sequence = names->sequence;
            prompt.names    = names->names;
            prompt.cls_pe   = models_->adapt(names->names);
            const double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
            std::cout << "[TextEncoder] " << prompt.names.size() << " classes, " << fresh
                      << " newly encoded, " << static_cast<int>(ms) << " ms\n";
            text_prompt.SetData(std::move(prompt));
        } catch (const std::exception& e) {
            // Keep the previous text_prompt; a later list is tried again.
            std::cerr << "[TextEncoder] encoding failed: " << e.what() << "\n";
        }
    }
}

} // namespace yoloe
