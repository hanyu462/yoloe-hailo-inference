// Turns class names into text embeddings: TextInput -> TextEncoder. The
// reader below only reads the text_prompt buffer and prints every new prompt.
//   ./build/test_text_encoder [--no-window] [--save out.bin] [name ...]
//     --no-window   no text prompt window: encode the given names once
//     --save        write the first text_prompt's cls_pe (raw float32) to this file
//     name          initial class names (default: person)
// Model files are read relative to the working directory: run from the repo root.
// Ctrl-C to stop.

#include "common/latest_buffer.hpp"
#include "io/text/class_names.hpp"
#include "io/text/text_input.hpp"
#include "text/text_encoder.hpp"
#include "text/text_prompt.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

static std::atomic<bool> g_stop{false};

namespace {

// Consumer side: the buffer is its only input.
void read_text_prompts(const LatestBuffer<yoloe::TextPrompt>& text_prompt, std::string save, bool once) {
    bool has_read = false;
    uint64_t last_sequence = 0;
    while (!g_stop) {
        const auto prompt = text_prompt.GetData();
        if (!prompt || (has_read && prompt->sequence == last_sequence)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            continue;
        }
        has_read      = true;
        last_sequence = prompt->sequence;
        std::printf("[test_text_encoder] sequence %llu, %d classes\n",
                    static_cast<unsigned long long>(prompt->sequence), prompt->num_classes());
        for (int c = 0; c < prompt->num_classes(); ++c) {
            const float* pe = prompt->cls_pe.data() + static_cast<size_t>(c) * yoloe::kEmbedChannels;
            double norm = 0.0;
            for (int i = 0; i < yoloe::kEmbedChannels; ++i) norm += static_cast<double>(pe[i]) * pe[i];
            std::printf("  %d  %-20s norm %.4f  first %+.4f %+.4f %+.4f\n", c, prompt->names[c].c_str(),
                        std::sqrt(norm), pe[0], pe[1], pe[2]);
        }
        if (!save.empty()) {
            std::ofstream(save, std::ios::binary)
                .write(reinterpret_cast<const char*>(prompt->cls_pe.data()),
                       static_cast<std::streamsize>(prompt->cls_pe.size() * sizeof(float)));
            std::printf("[test_text_encoder] saved %s\n", save.c_str());
            save.clear();
        }
        if (once) return;
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    bool window = true;
    std::string save;
    yoloe::ClassNames initial;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--no-window") window = false;
        else if (arg == "--save" && i + 1 < argc) save = argv[++i];
        else initial.names.push_back(arg);
    }
    if (initial.names.empty()) initial.names = {"person"};

    std::signal(SIGINT,  [](int) { g_stop = true; });
    std::signal(SIGTERM, [](int) { g_stop = true; });

    yoloe::TextInput input;
    LatestBuffer<yoloe::ClassNames> fixed_names;  // stands in for the window
    if (window) {
        yoloe::TextInputConfig input_config;
        input_config.initial_names = initial.names;
        if (!input.start(input_config)) return 1;
    } else {
        fixed_names.SetData(initial);
    }

    yoloe::TextEncoder encoder;
    if (!encoder.start(yoloe::TextEncoderConfig(), window ? input.class_names : fixed_names)) {
        input.stop();
        return 1;
    }

    read_text_prompts(encoder.text_prompt, save, !window);

    encoder.stop();
    input.stop();
    return 0;
}
