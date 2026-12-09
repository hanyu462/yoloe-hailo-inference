#pragma once

#include "common/latest_buffer.hpp"
#include "io/camera/color_frame.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>

namespace cv { class VideoCapture; }

namespace yoloe {

struct CameraCaptureConfig {
    int color_width  = 1280;
    int color_height = 720;
    int color_fps    = 30;

    // Empty = the Raspberry Pi camera (libcamera through GStreamer, see
    // rpi_camera_pipeline). Otherwise a video file, an image sequence
    // ("dir/image%d.png") or a GStreamer pipeline, opened as-is — for runs
    // without the camera. Files are read at color_fps, like a camera would
    // deliver them.
    std::string source;

    // A file that ends starts again from its first frame. false = the capture
    // stops there and color_frame goes stale. Not used for the camera.
    bool loop = true;

    std::string color_frame_id = "camera_color";
};

// GStreamer pipeline that delivers BGR frames from the Raspberry Pi camera.
std::string rpi_camera_pipeline(const CameraCaptureConfig& config);

// Camera device reader (Thread). Owns a worker that pulls frames from the
// Raspberry Pi camera and writes the raw ColorFrame to color_frame. No
// preprocessing, no inference here; the consumer threads read the buffer
// at their own pace and never block this one.
class CameraCapture {
public:
    CameraCapture();
    ~CameraCapture();

    bool start(const CameraCaptureConfig& config);
    void stop();

    LatestBuffer<ColorFrame> color_frame;

private:
    void run();

    CameraCaptureConfig               config_;
    std::unique_ptr<cv::VideoCapture> capture_;
    std::atomic<bool>                 running_{false};
    std::atomic<uint64_t>             sequence_{0};
    std::thread                       worker_;
};

} // namespace yoloe
