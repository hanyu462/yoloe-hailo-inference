#pragma once

#include "common/latest_buffer.hpp"
#include "io/text/class_names.hpp"

#include <atomic>
#include <string>
#include <thread>
#include <vector>

namespace yoloe {

struct TextInputConfig {
    // The export fixes the text adapter at 10 classes (--num-classes).
    int max_classes = 10;

    // Applied at start, so class_names has data before anything is typed.
    std::vector<std::string> initial_names = {"person"};

    std::string window_name = "text prompt";
    int window_width = 720;
};

// Text prompt input (Thread). Owns a worker that shows a small window, takes
// what is typed in it and, on Enter, writes the list of class names to
// class_names. It knows nothing about the model: turning the names into text
// embeddings is the reader's job.
//   type          class names separated by commas
//   Enter         apply
//   Backspace     delete the last character
//   Esc           back to the applied list
// The window needs a display; all of its GUI calls stay in the worker.
class TextInput {
public:
    TextInput();
    ~TextInput();

    bool start(const TextInputConfig& config);
    void stop();

    LatestBuffer<ClassNames> class_names;

private:
    void run();
    void apply();
    void draw() const;

    TextInputConfig          config_;
    std::vector<std::string> applied_;   // what class_names holds
    std::string              line_;      // being typed
    std::string              message_;   // result of the last Enter
    bool                     message_is_error_ = false;
    std::uint64_t            sequence_ = 0;
    std::atomic<bool>        running_{false};
    std::thread              worker_;
};

} // namespace yoloe
