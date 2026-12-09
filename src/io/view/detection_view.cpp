#include "io/view/detection_view.hpp"

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <iostream>

namespace yoloe {

namespace {

constexpr int kPollMs = 5;

cv::Scalar class_color(int class_id) {
    static const cv::Scalar colors[] = {{56, 56, 255}, {151, 157, 255}, {31, 112, 255}, {29, 178, 255},
                                        {49, 210, 207}, {10, 249, 72}, {23, 204, 146}, {134, 219, 61},
                                        {52, 147, 26}, {187, 212, 0}, {168, 153, 44}, {255, 194, 0}};
    return colors[class_id % 12];
}

}  // namespace

cv::Mat draw_detections(const ColorFrame& frame, const Detections& detections) {
    const std::vector<std::string>& names = detections.class_names;
    cv::Mat image = cv::Mat(frame.height, frame.width, CV_8UC3,
                            const_cast<std::uint8_t*>(frame.data.data()), frame.stride_bytes).clone();
    const LetterboxInfo& lb = detections.letterbox;
    const float stride = static_cast<float>(detections.mask_stride);
    for (const Detection& d : detections.items) {
        const cv::Scalar color = class_color(d.class_id);
        if (!d.mask.empty()) {
            // mask rectangle (prototype pixels) -> rectangle in the frame
            const float x1 = (d.mask_x * stride - lb.pad_x) / lb.scale;
            const float y1 = (d.mask_y * stride - lb.pad_y) / lb.scale;
            const float x2 = ((d.mask_x + d.mask_width) * stride - lb.pad_x) / lb.scale;
            const float y2 = ((d.mask_y + d.mask_height) * stride - lb.pad_y) / lb.scale;
            const cv::Rect full(cvRound(x1), cvRound(y1), cvRound(x2 - x1), cvRound(y2 - y1));
            const cv::Rect visible = full & cv::Rect(0, 0, image.cols, image.rows);
            if (visible.area() > 0 && full.area() > 0) {
                const cv::Mat small(d.mask_height, d.mask_width, CV_8UC1, const_cast<std::uint8_t*>(d.mask.data()));
                cv::Mat big;
                cv::resize(small, big, full.size(), 0, 0, cv::INTER_LINEAR);
                const cv::Mat mask = big(visible - full.tl()) > 127;
                cv::Mat region = image(visible);
                cv::Mat tinted(region.size(), region.type(), color);
                cv::addWeighted(region, 0.5, tinted, 0.5, 0.0, tinted);
                tinted.copyTo(region, mask);
            }
        }
        const cv::Rect box(cv::Point(cvRound(d.x1), cvRound(d.y1)), cv::Point(cvRound(d.x2), cvRound(d.y2)));
        cv::rectangle(image, box, color, 2);
        char label[96];
        std::snprintf(label, sizeof(label), "%s %.2f", names[d.class_id].c_str(), d.score);
        cv::putText(image, label, cv::Point(box.x, std::max(18, box.y - 6)), cv::FONT_HERSHEY_SIMPLEX, 0.6,
                    cv::Scalar(0, 0, 0), 3);
        cv::putText(image, label, cv::Point(box.x, std::max(18, box.y - 6)), cv::FONT_HERSHEY_SIMPLEX, 0.6,
                    color, 1);
    }
    return image;
}

DetectionView::DetectionView() = default;
DetectionView::~DetectionView() { stop(); }

bool DetectionView::start(const DetectionViewConfig& config, const LatestBuffer<Detections>& detections,
                          const LatestBuffer<ColorFrame>& color_frame) {
    if (running_) return true;
    stop();
    config_      = config;
    detections_  = &detections;
    color_frame_ = &color_frame;
    closed_      = false;
    running_     = true;
    worker_      = std::thread(&DetectionView::run, this);
    std::cout << "[DetectionView] started\n";
    return true;
}

void DetectionView::stop() {
    running_ = false;
    if (worker_.joinable())
        worker_.join();
}

void DetectionView::run() {
    try {
        bool has_shown = false;
        uint64_t last_sequence = 0;
        while (running_) {
            // A new frame is a new picture; the detections on it may be a frame or two older.
            const auto frame = color_frame_->GetData();
            if (frame && (!has_shown || frame->sequence != last_sequence)) {
                has_shown     = true;
                last_sequence = frame->sequence;
                const auto detections = detections_->GetData();
                cv::imshow(config_.window_name, draw_detections(*frame, detections ? *detections : Detections()));
            }
            const int key = cv::waitKey(kPollMs);
            if (key == 'q' || key == 27) {
                closed_ = true;
                break;
            }
        }
        cv::destroyWindow(config_.window_name);
    } catch (const std::exception& e) {
        std::cerr << "[DetectionView] window stopped on error: " << e.what() << "\n";
    }
    running_ = false;
}

} // namespace yoloe
