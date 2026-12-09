#pragma once

#include "common/latest_buffer.hpp"
#include "io/text/class_names.hpp"
#include "text/text_prompt.hpp"

#include <atomic>
#include <memory>
#include <string>
#include <thread>

namespace yoloe {

struct TextEncoderConfig {
    // Relative to the working directory: run from the repo root.
    std::string encoder_path = "model/text/mobileclip2_b.ts";      // MobileCLIP text encoder (TorchScript)
    std::string adapter_path = "model/text/yoloe-26s-text.ts";     // text adapter of the YOLOE checkpoint
    std::string merges_path  = "model/text/clip_bpe_merges.txt";   // tokenizer vocabulary

    int num_threads = 2;   // CPU threads of one encoder run; the rest stay free for the other threads
    int poll_ms     = 50;  // how often class_names is checked for a new list
};

// Text encoder (Thread). Owns a worker that turns the class names into text
// embeddings on the CPU:
//   name -> CLIP tokenizer -> MobileCLIP text encoder -> text adapter -> cls_pe
// and writes them to text_prompt. It computes only when class_names holds a
// new list (its sequence changed), and then only for the names it has not
// encoded before; otherwise it sleeps. The readers keep using the previous
// text_prompt until the new one is written.
class TextEncoder {
public:
    TextEncoder();
    ~TextEncoder();

    // `class_names` must outlive this object (it is only read).
    bool start(const TextEncoderConfig& config, const LatestBuffer<ClassNames>& class_names);
    void stop();

    LatestBuffer<TextPrompt> text_prompt;

private:
    struct Models;  // tokenizer + TorchScript modules; keeps libtorch out of this header
    void run();

    TextEncoderConfig               config_;
    const LatestBuffer<ClassNames>* class_names_ = nullptr;
    std::unique_ptr<Models>         models_;
    std::atomic<bool>               running_{false};
    std::thread                     worker_;
};

} // namespace yoloe
