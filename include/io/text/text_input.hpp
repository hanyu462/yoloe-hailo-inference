#pragma once

#include "common/latest_buffer.hpp"
#include "io/text/class_names.hpp"

#include <atomic>
#include <string>
#include <thread>
#include <vector>

namespace yoloe {

struct TextInputConfig {
    // Number of input fields. The export fixes the text adapter at 10
    // classes (--num-classes).
    int max_classes = 10;

    // Applied at start, so class_names has data before anything is typed.
    std::vector<std::string> initial_names = {"person"};

    std::string window_title = "text prompt";
};

// Text prompt input (Thread). Owns a worker that shows a small Qt window with
// one input field per class and, on Enter or "Apply", writes the names in the
// fields to class_names (empty fields are skipped). It knows nothing about
// the model: turning the names into text embeddings is the reader's job.
// The window needs a display. The whole Qt application lives in the worker,
// so the process must not use Qt anywhere else (cv::imshow of a Qt-built
// OpenCV included). Closing the window ends the worker; the applied names
// stay in the buffer.
class TextInput {
public:
    TextInput();
    ~TextInput();

    bool start(const TextInputConfig& config);
    void stop();

    LatestBuffer<ClassNames> class_names;

private:
    void run();
    // Applies the fields; returns the line to show and whether it is an error.
    std::string apply(const std::vector<std::string>& fields, bool* is_error);

    TextInputConfig          config_;
    std::vector<std::string> applied_;   // what class_names holds
    std::uint64_t            sequence_ = 0;
    std::atomic<bool>        running_{false};
    std::thread              worker_;
};

} // namespace yoloe
