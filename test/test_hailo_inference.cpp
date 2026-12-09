// Runs CameraCapture -> HailoInference as a standalone process. The reader
// below only reads the inference `hef_output` buffer; once a second it prints the
// capture rate, the inference rate, the time per stage and the latency from
// capture to result.
//   ./build/test_hailo_inference [hef] [source]
//     hef      .hef compiled by yoloe-hailo-export (default model/hef/yoloe-26s.hef)
//     source   empty or "rpi" = Raspberry Pi camera; else a video file,
//              image sequence ("dir/image%d.png") or GStreamer pipeline
// Ctrl-C / SIGTERM to stop; also stops when the output goes stale.

#include "common/latest_buffer.hpp"
#include "inference/hailo_inference.hpp"
#include "inference/hef_output.hpp"
#include "io/camera/camera_capture.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <string>
#include <thread>

static std::atomic<bool> g_stop{false};

namespace {

constexpr double kStaleMs = 3000.0;  // no new result for this long = the pipeline is gone

void print_tensor(const char* level, const char* name, const yoloe::Tensor& t) {
    if (t.empty()) return;
    std::printf("[test_hailo_inference]   %-9s %-10s %3dx%-3dx%-3d  scale %.6f  zp %5.1f\n",
                level, name, t.height, t.width, t.channels, t.qp_scale, t.qp_zp);
}

void print_hef_output(const yoloe::HefOutput& out) {
    std::printf("[test_hailo_inference] frame %dx%d  letterbox scale %.4f pad (%d, %d)  masks %s\n",
                out.image_width, out.image_height, out.letterbox.scale, out.letterbox.pad_x,
                out.letterbox.pad_y, out.has_masks() ? "yes" : "no");
    for (const auto& level : out.levels) {
        const std::string name = "stride " + std::to_string(level.stride);
        print_tensor(name.c_str(), "box", level.box);
        print_tensor(name.c_str(), "embedding", level.embedding);
        print_tensor(name.c_str(), "mask_coeff", level.mask_coeff);
    }
    print_tensor("", "proto", out.proto);
}

// Consumer side: the buffer is its only input.
void read_hef_outputs(const LatestBuffer<yoloe::HefOutput>& hef_output) {
    uint64_t last_sequence = 0, read = 0, first_in_window = 0;
    bool has_read = false;
    double preprocess_ms = 0.0, infer_ms = 0.0, latency_ms = 0.0;
    auto window = std::chrono::steady_clock::now();

    while (!g_stop) {
        const auto stamped = hef_output.GetDataWithTime();
        if (stamped.HasData() && stamped.GetAgeMs() > kStaleMs) {
            std::printf("[test_hailo_inference] hef_output is stale (%.0f ms), stopping\n", stamped.GetAgeMs());
            return;
        }
        const auto& out = stamped.data;
        if (out && (!has_read || out->sequence != last_sequence)) {
            if (!has_read) {
                print_hef_output(*out);
                first_in_window = out->sequence;
            }
            has_read      = true;
            last_sequence = out->sequence;
            ++read;
            preprocess_ms += out->preprocess_ms;
            infer_ms      += out->infer_ms;
            // stamp_ns and the buffer timestamp are both on the steady clock.
            latency_ms += std::chrono::duration<double, std::milli>(
                stamped.timestamp.time_since_epoch() - std::chrono::nanoseconds(out->stamp_ns)).count();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));

        const auto now = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(now - window).count();
        if (sec >= 1.0 && read > 0) {
            std::printf("[test_hailo_inference] captured %.1f fps  inferred %.1f fps  "
                        "letterbox %.1f ms  hef %.1f ms  capture->result %.1f ms\n",
                        (last_sequence - first_in_window + 1) / sec, read / sec,
                        preprocess_ms / read, infer_ms / read, latency_ms / read);
            first_in_window = last_sequence + 1;
            read = 0;
            preprocess_ms = infer_ms = latency_ms = 0.0;
            window = now;
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    yoloe::HailoInferenceConfig inference_config;
    if (argc >= 2) inference_config.hef_path = argv[1];
    yoloe::CameraCaptureConfig camera_config;
    if (argc >= 3 && std::string(argv[2]) != "rpi") camera_config.source = argv[2];

    std::signal(SIGINT,  [](int) { g_stop = true; });
    std::signal(SIGTERM, [](int) { g_stop = true; });

    yoloe::CameraCapture capture;
    yoloe::HailoInference inference;
    if (!capture.start(camera_config)) return 1;
    if (!inference.start(inference_config, capture.color_frame)) {
        capture.stop();
        return 1;
    }

    read_hef_outputs(inference.hef_output);

    // Tear down downstream-first: inference before capture.
    inference.stop();
    capture.stop();
    return 0;
}
