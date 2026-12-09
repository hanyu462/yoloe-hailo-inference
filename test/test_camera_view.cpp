// Shows the camera image in a window. Like the inference thread will, the
// viewer knows nothing about the camera and only reads the color_frame buffer.
//   ./test_camera_view [source]
//     source   empty or "rpi" = Raspberry Pi camera; else a video file,
//              image sequence ("dir/image%d.png") or GStreamer pipeline
// Needs a display (run it on the Pi's desktop, or over `ssh -X`).
// q / Esc / Ctrl-C to stop; also stops when the buffer goes stale.

#include "common/latest_buffer.hpp"
#include "io/camera/camera_capture.hpp"
#include "io/camera/color_frame.hpp"

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>

#include <atomic>
#include <csignal>
#include <cstdio>
#include <string>

static std::atomic<bool> g_stop{false};

namespace {

constexpr double kStaleMs = 1000.0;  // no new frame for this long = the stream is gone
constexpr char   kWindow[] = "color_frame";

// Consumer side: the buffer is its only input.
void view_color_frames(const LatestBuffer<yoloe::ColorFrame>& color_frame) {
    uint64_t last_sequence = 0;
    bool has_shown = false;

    while (!g_stop) {
        const auto stamped = color_frame.GetDataWithTime();
        if (stamped.HasData() && stamped.GetAgeMs() > kStaleMs) {
            std::printf("[test_camera_view] color_frame is stale (%.0f ms), stopping\n", stamped.GetAgeMs());
            return;
        }
        const auto& frame = stamped.data;
        if (frame && (!has_shown || frame->sequence != last_sequence)) {
            has_shown     = true;
            last_sequence = frame->sequence;
            // Wraps the frame's bytes without copying; `frame` keeps them alive.
            const cv::Mat image(frame->height, frame->width, CV_8UC3,
                                const_cast<std::uint8_t*>(frame->data.data()), frame->stride_bytes);
            cv::imshow(kWindow, image);
        }
        const int key = cv::waitKey(5);
        if (key == 'q' || key == 27) return;
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    yoloe::CameraCaptureConfig config;
    if (argc >= 2 && std::string(argv[1]) != "rpi") config.source = argv[1];

    std::signal(SIGINT,  [](int) { g_stop = true; });
    std::signal(SIGTERM, [](int) { g_stop = true; });

    yoloe::CameraCapture capture;
    if (!capture.start(config)) return 1;

    view_color_frames(capture.color_frame);

    capture.stop();
    return 0;
}
