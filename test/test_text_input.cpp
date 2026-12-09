// Opens the text prompt window. The reader below knows nothing about the
// window and only reads the class_names buffer: it prints the list every time
// a new one is applied.
//   ./build/test_text_input [name ...]
//     name   initial class names (default: person)
// Needs a display (run it on the Pi's desktop, or over `ssh -X`).
// Ctrl-C to stop (closing the window leaves the last applied names in the buffer).

#include "common/latest_buffer.hpp"
#include "io/text/class_names.hpp"
#include "io/text/text_input.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <thread>

static std::atomic<bool> g_stop{false};

namespace {

// Consumer side: the buffer is its only input.
void read_class_names(const LatestBuffer<yoloe::ClassNames>& class_names) {
    bool has_read = false;
    uint64_t last_sequence = 0;
    while (!g_stop) {
        const auto names = class_names.GetData();
        if (names && (!has_read || names->sequence != last_sequence)) {
            has_read      = true;
            last_sequence = names->sequence;
            std::printf("[test_text_input] sequence %llu, %zu classes:",
                        static_cast<unsigned long long>(names->sequence), names->names.size());
            for (const std::string& name : names->names) std::printf(" '%s'", name.c_str());
            std::printf("\n");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    yoloe::TextInputConfig config;
    if (argc >= 2) config.initial_names.assign(argv + 1, argv + argc);

    std::signal(SIGINT,  [](int) { g_stop = true; });
    std::signal(SIGTERM, [](int) { g_stop = true; });

    yoloe::TextInput input;
    if (!input.start(config)) return 1;

    read_class_names(input.class_names);

    input.stop();
    return 0;
}
