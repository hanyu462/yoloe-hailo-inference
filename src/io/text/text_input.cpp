#include "io/text/text_input.hpp"

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <iostream>

namespace yoloe {

namespace {

constexpr int kKeyBackspace = 8, kKeyDelete = 127, kKeyEnter = 13, kKeyNewline = 10, kKeyEscape = 27;
constexpr int kPollMs = 30;

constexpr int    kMargin = 16, kRow = 28;
constexpr double kFontScale = 0.6;
const cv::Scalar kBackground(32, 32, 32), kText(230, 230, 230), kDim(140, 140, 140),
                 kBox(70, 70, 70), kOk(120, 220, 120), kError(90, 90, 255);

std::string trim(const std::string& s) {
    const auto begin = s.find_first_not_of(" \t");
    if (begin == std::string::npos) return "";
    return s.substr(begin, s.find_last_not_of(" \t") - begin + 1);
}

std::string join(const std::vector<std::string>& names) {
    std::string text;
    for (const std::string& name : names) text += (text.empty() ? "" : ", ") + name;
    return text;
}

void put(cv::Mat& image, const std::string& text, int x, int baseline, const cv::Scalar& color) {
    cv::putText(image, text, cv::Point(x, baseline), cv::FONT_HERSHEY_SIMPLEX, kFontScale, color, 1, cv::LINE_AA);
}

int width_of(const std::string& text) {
    int baseline = 0;
    return cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, kFontScale, 1, &baseline).width;
}

}  // namespace

bool parse_class_names(const std::string& text, int max_classes,
                       std::vector<std::string>* names, std::string* error) {
    names->clear();
    size_t begin = 0;
    while (begin <= text.size()) {
        size_t end = text.find(',', begin);
        if (end == std::string::npos) end = text.size();
        const std::string name = trim(text.substr(begin, end - begin));
        if (!name.empty() && std::find(names->begin(), names->end(), name) == names->end())
            names->push_back(name);
        begin = end + 1;
    }
    if (names->empty()) {
        *error = "type at least one class name";
        return false;
    }
    if (static_cast<int>(names->size()) > max_classes) {
        *error = std::to_string(names->size()) + " classes, at most " + std::to_string(max_classes);
        return false;
    }
    return true;
}

TextInput::TextInput() = default;
TextInput::~TextInput() { stop(); }

bool TextInput::start(const TextInputConfig& config) {
    if (running_) return true;
    stop();
    config_ = config;

    std::string error;
    if (!parse_class_names(join(config_.initial_names), config_.max_classes, &applied_, &error)) {
        std::cerr << "[TextInput] initial class names: " << error << "\n";
        return false;
    }
    line_     = join(applied_);
    message_  = "";
    sequence_ = 0;
    ClassNames initial;
    initial.sequence = sequence_;
    initial.names    = applied_;
    class_names.SetData(std::move(initial));

    running_ = true;
    worker_  = std::thread(&TextInput::run, this);
    std::cout << "[TextInput] started with: " << join(applied_) << "\n";
    return true;
}

void TextInput::stop() {
    running_ = false;
    if (worker_.joinable())
        worker_.join();
}

void TextInput::apply() {
    std::vector<std::string> names;
    std::string error;
    if (!parse_class_names(line_, config_.max_classes, &names, &error)) {
        message_          = error;
        message_is_error_ = true;
        return;
    }
    message_is_error_ = false;
    line_ = join(names);
    if (names == applied_) {
        message_ = "no change";
        return;
    }
    applied_ = names;
    message_ = "applied " + std::to_string(applied_.size()) + (applied_.size() == 1 ? " class" : " classes");
    ClassNames next;
    next.sequence = ++sequence_;
    next.names    = applied_;
    class_names.SetData(std::move(next));
    std::cout << "[TextInput] applied: " << join(applied_) << "\n";
}

void TextInput::draw() const {
    const int width  = config_.window_width;
    const int height = kMargin * 2 + kRow * (6 + config_.max_classes);
    cv::Mat image(height, width, CV_8UC3, kBackground);
    int y = kMargin + 18;

    put(image, "classes to detect, separated by commas (at most " + std::to_string(config_.max_classes) + ")",
        kMargin, y, kDim);
    y += kRow;

    // Input line; when it is wider than the box, show its end.
    const cv::Rect box(kMargin, y - 20, width - 2 * kMargin, kRow + 2);
    cv::rectangle(image, box, kBox, cv::FILLED);
    std::string shown = line_ + "_";
    while (shown.size() > 1 && width_of(shown) > box.width - 16) shown.erase(0, 1);
    put(image, shown, box.x + 8, y, kText);
    y += kRow + 8;

    put(image, "Enter: apply    Backspace: delete    Esc: back to the applied list", kMargin, y, kDim);
    y += kRow;
    if (!message_.empty()) put(image, message_, kMargin, y, message_is_error_ ? kError : kOk);
    y += kRow + 4;

    put(image, "detecting now:", kMargin, y, kDim);
    for (size_t i = 0; i < applied_.size(); ++i) {
        y += kRow;
        put(image, std::to_string(i) + "  " + applied_[i], kMargin + 12, y, kText);
    }
    cv::imshow(config_.window_name, image);
}

void TextInput::run() {
    try {
        cv::namedWindow(config_.window_name, cv::WINDOW_AUTOSIZE);
        while (running_) {
            draw();
            const int key = cv::waitKey(kPollMs);
            if (key < 0) continue;
            const int ch = key & 0xFF;
            if (ch == kKeyEnter || ch == kKeyNewline) {
                apply();
            } else if (ch == kKeyBackspace || ch == kKeyDelete) {
                if (!line_.empty()) line_.pop_back();
            } else if (ch == kKeyEscape) {
                line_    = join(applied_);
                message_ = "";
            } else if (key < 128 && ch >= 32 && ch < 127) {  // printable ASCII
                line_.push_back(static_cast<char>(ch));
                message_ = "";
            }
        }
        cv::destroyWindow(config_.window_name);
    } catch (const std::exception& e) {
        // No display, or the window system failed: the applied list stays in the buffer.
        std::cerr << "[TextInput] window stopped on error: " << e.what() << "\n";
        running_ = false;
    }
}

} // namespace yoloe
