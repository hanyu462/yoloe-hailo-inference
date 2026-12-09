// Runs CameraCapture as a standalone process. The reader below stands in for
// the inference thread: it knows nothing about the camera and only reads the
// color_frame buffer, at its own pace. Once a second it prints the capture
// rate (from the frame sequence) and the rate it actually read at.
//   ./test_camera_capture [source] [reader_ms]
//     source      empty or "rpi" = Raspberry Pi camera; else a video file,
//                 image sequence ("dir/image%d.png") or GStreamer pipeline
//     reader_ms   time the reader spends per frame (default 100). The capture
//                 rate must not depend on it.
// Ctrl-C / SIGTERM to stop; also stops when the buffer goes stale.

#include "common/latest_buffer.hpp"
#include "io/camera/camera_capture.hpp"
#include "io/camera/color_frame.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>

static std::atomic<bool> g_stop{false};

namespace {

constexpr double kStaleMs = 1000.0;  // no new frame for this long = the stream is gone

// Consumer side: the buffer is its only input.
void read_color_frames(const LatestBuffer<yoloe::ColorFrame>& color_frame, int reader_ms) {
    uint64_t last_sequence = 0, read = 0, captured_before = 0;
    bool has_read = false;
    auto window = std::chrono::steady_clock::now();

    while (!g_stop) {
        const auto stamped = color_frame.GetDataWithTime();
        if (stamped.HasData() && stamped.GetAgeMs() > kStaleMs) {
            std::printf("[test_camera_capture] color_frame is stale (%.0f ms), stopping\n", stamped.GetAgeMs());
            return;
        }
        const auto& frame = stamped.data;
        if (frame && (!has_read || frame->sequence != last_sequence)) {
            has_read      = true;
            last_sequence = frame->sequence;
            ++read;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(reader_ms));  // "inference"

        const auto now = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(now - window).count();
        if (sec >= 1.0 && frame) {
            const uint64_t captured = frame->sequence + 1;
            std::printf("[test_camera_capture] %dx%d  captured %.1f fps  read %.1f fps  age %.1f ms\n",
                        frame->width, frame->height, (captured - captured_before) / sec, read / sec,
                        stamped.GetAgeMs());
            captured_before = captured;
            read   = 0;
            window = now;
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    yoloe::CameraCaptureConfig config;
    if (argc >= 2 && std::string(argv[1]) != "rpi") config.source = argv[1];
    const int reader_ms = (argc >= 3) ? std::atoi(argv[2]) : 100;

    std::signal(SIGINT,  [](int) { g_stop = true; });
    std::signal(SIGTERM, [](int) { g_stop = true; });

    yoloe::CameraCapture capture;
    if (!capture.start(config)) return 1;

    read_color_frames(capture.color_frame, reader_ms);

    capture.stop();
    return 0;
}
