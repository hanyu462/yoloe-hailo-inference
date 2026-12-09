#include "io/camera/camera_capture.hpp"

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

#include <chrono>
#include <cstring>
#include <iostream>

namespace yoloe {

std::string rpi_camera_pipeline(const CameraCaptureConfig& config) {
    // The format must be named: without it libcamerasrc configures a raw
    // Bayer stream and the pipeline fails with "Internal data stream error".
    // BGR comes straight from the ISP, so no videoconvert is needed.
    return "libcamerasrc ! video/x-raw,format=BGR,width=" + std::to_string(config.color_width) +
           ",height=" + std::to_string(config.color_height) +
           ",framerate=" + std::to_string(config.color_fps) + "/1"
           " ! appsink drop=true max-buffers=1";
}

CameraCapture::CameraCapture() = default;
CameraCapture::~CameraCapture() { stop(); }

bool CameraCapture::start(const CameraCaptureConfig& config) {
    if (running_) return true;
    stop();  // join a worker that ended on its own
    config_ = config;

    std::cout << "[CameraCapture] opening "
              << (config_.source.empty() ? "the Raspberry Pi camera" : config_.source) << "\n";
    capture_.reset(new cv::VideoCapture());
    try {
        if (config_.source.empty())
            capture_->open(rpi_camera_pipeline(config_), cv::CAP_GSTREAMER);
        else
            capture_->open(config_.source);
    } catch (const std::exception& e) {
        std::cerr << "[CameraCapture] open failed: " << e.what() << "\n";
    }
    if (!capture_->isOpened()) {
        std::cerr << "[CameraCapture] cannot open "
                  << (config_.source.empty() ? "the Raspberry Pi camera" : config_.source)
                  << "\n  Check the camera cable and that gstreamer1.0-libcamera is installed.\n";
        capture_.reset();
        return false;
    }

    sequence_ = 0;
    running_  = true;
    worker_   = std::thread(&CameraCapture::run, this);
    std::cout << "[CameraCapture] started color "
              << config_.color_width << "x" << config_.color_height
              << "@" << config_.color_fps << "\n";
    return true;
}

void CameraCapture::stop() {
    running_ = false;
    if (worker_.joinable())
        worker_.join();
    capture_.reset();
}

void CameraCapture::run() {
    // A file has no clock of its own: pace it like the camera would.
    const bool paced = !config_.source.empty();
    const auto period = std::chrono::nanoseconds(1'000'000'000LL / (config_.color_fps > 0 ? config_.color_fps : 30));
    auto next = std::chrono::steady_clock::now();

    cv::Mat image;
    uint64_t frames_since_open = 0;
    while (running_) {
        try {
            if (!capture_->read(image) || image.empty()) {
                // End of a file: open it again, unless it gave no frame at all.
                if (paced && config_.loop && frames_since_open > 0 && capture_->open(config_.source)) {
                    frames_since_open = 0;
                    continue;
                }
                std::cerr << "[CameraCapture] capture stopped: no more frames\n";
                running_ = false;
                break;
            }
            ++frames_since_open;
            const auto now = std::chrono::steady_clock::now();

            ColorFrame frame;
            frame.width        = image.cols;
            frame.height       = image.rows;
            frame.stride_bytes = image.cols * 3;
            frame.sequence     = sequence_.fetch_add(1);
            frame.stamp_ns     = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     now.time_since_epoch()).count();
            frame.frame_id     = config_.color_frame_id;
            frame.data.resize(static_cast<size_t>(frame.stride_bytes) * frame.height);
            for (int y = 0; y < image.rows; ++y)  // row by row: a cv::Mat row may be padded
                std::memcpy(frame.data.data() + static_cast<size_t>(y) * frame.stride_bytes,
                            image.ptr(y), frame.stride_bytes);
            color_frame.SetData(std::move(frame));

            if (paced) {
                next += period;
                std::this_thread::sleep_until(next);
            }
        } catch (const std::exception& e) {
            // Same policy as kist-ext-sensor-io: a device hiccup must not take
            // the process down. Log and stop capturing; the buffer goes stale.
            std::cerr << "[CameraCapture] capture stopped on error: " << e.what() << "\n";
            running_ = false;
        }
    }
}

} // namespace yoloe
