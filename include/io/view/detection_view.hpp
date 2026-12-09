#pragma once

#include "common/latest_buffer.hpp"
#include "io/camera/color_frame.hpp"
#include "postprocess/detections.hpp"

#include <opencv2/core.hpp>

#include <atomic>
#include <string>
#include <thread>

namespace yoloe {

// Boxes, labels and masks of `detections` on a copy of `frame` (BGR).
cv::Mat draw_detections(const ColorFrame& frame, const Detections& detections);

struct DetectionViewConfig {
    std::string window_name = "detections";
};

// Result viewer (Thread). Owns a worker that shows the latest color frame
// with the latest detections drawn on it, in a window. It only reads the two
// buffers, at its own pace. q / Esc in the window sets closed().
// The window needs a display; all of its GUI calls stay in the worker.
class DetectionView {
public:
    DetectionView();
    ~DetectionView();

    // The buffers must outlive this object (they are only read).
    bool start(const DetectionViewConfig& config, const LatestBuffer<Detections>& detections,
               const LatestBuffer<ColorFrame>& color_frame);
    void stop();

    bool closed() const { return closed_; }

private:
    void run();

    DetectionViewConfig             config_;
    const LatestBuffer<Detections>* detections_  = nullptr;
    const LatestBuffer<ColorFrame>* color_frame_ = nullptr;
    std::atomic<bool>               closed_{false};
    std::atomic<bool>               running_{false};
    std::thread                     worker_;
};

} // namespace yoloe
