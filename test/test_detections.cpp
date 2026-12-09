// Runs the whole pipeline as a standalone process:
//   CameraCapture -> HailoInference -> Postprocessor
//   TextInput -> TextEncoder  ----------^   (the classes to detect)
// The reader below only reads the `detections` buffer (and `color_frame`, to
// draw on). Once a second it prints the rates, the time per stage and the
// detections of the latest frame.
//   ./build/test_detections [--classes "a,b"] [--window] [--show] [--save out.jpg]
//                           [--source SRC] [--hef HEF] [--score T]
//     --classes  class names, separated by commas (default: person)
//     --window   open the text prompt window to change the classes while running
//     --show     draw boxes and masks in a window (needs a display)
//     --save     write one annotated frame to this file after ~2 s, then keep running
//     --source   empty or "rpi" = Raspberry Pi camera; else a video file,
//                image sequence ("dir/image%d.png") or GStreamer pipeline
//     --hef      default model/hef/yoloe-26s.hef
//     --score    score threshold (default 0.25)
// Model files are read relative to the working directory: run from the repo root.
// q / Esc (window) or Ctrl-C to stop; also stops when the detections go stale.

#include "common/latest_buffer.hpp"
#include "inference/hailo_inference.hpp"
#include "io/camera/camera_capture.hpp"
#include "io/text/class_names.hpp"
#include "io/text/text_input.hpp"
#include "postprocess/detections.hpp"
#include "postprocess/postprocessor.hpp"
#include "text/text_encoder.hpp"

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

static std::atomic<bool> g_stop{false};

namespace {

constexpr double kStaleMs = 3000.0;

cv::Scalar class_color(int class_id) {
    static const cv::Scalar colors[] = {{56, 56, 255}, {151, 157, 255}, {31, 112, 255}, {29, 178, 255},
                                        {49, 210, 207}, {10, 249, 72}, {23, 204, 146}, {134, 219, 61},
                                        {52, 147, 26}, {187, 212, 0}, {168, 153, 44}, {255, 194, 0}};
    return colors[class_id % 12];
}

// Boxes, labels and masks on a copy of the frame (BGR).
cv::Mat draw(const yoloe::ColorFrame& frame, const yoloe::Detections& detections) {
    const std::vector<std::string>& names = detections.class_names;
    cv::Mat image = cv::Mat(frame.height, frame.width, CV_8UC3,
                            const_cast<std::uint8_t*>(frame.data.data()), frame.stride_bytes).clone();
    const yoloe::LetterboxInfo& lb = detections.letterbox;
    const float stride = static_cast<float>(detections.mask_stride);
    for (const yoloe::Detection& d : detections.items) {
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

// Consumer side: buffers are its only inputs.
void read_detections(const LatestBuffer<yoloe::Detections>& detections,
                     const LatestBuffer<yoloe::ColorFrame>& color_frame, bool show, std::string save) {
    uint64_t last_sequence = 0, read = 0, first_in_window = 0;
    bool has_read = false;
    double infer_ms = 0.0, postprocess_ms = 0.0, latency_ms = 0.0;
    const auto begin = std::chrono::steady_clock::now();
    auto window = begin;

    while (!g_stop) {
        const auto stamped = detections.GetDataWithTime();
        if (stamped.HasData() && stamped.GetAgeMs() > kStaleMs) {
            std::printf("[test_detections] detections are stale (%.0f ms), stopping\n", stamped.GetAgeMs());
            return;
        }
        const auto& result = stamped.data;
        const bool fresh = result && (!has_read || result->sequence != last_sequence);
        if (fresh) {
            if (!has_read) first_in_window = result->sequence;
            has_read      = true;
            last_sequence = result->sequence;
            ++read;
            infer_ms       += result->infer_ms;
            postprocess_ms += result->postprocess_ms;
            latency_ms += std::chrono::duration<double, std::milli>(
                stamped.timestamp.time_since_epoch() - std::chrono::nanoseconds(result->stamp_ns)).count();
        }

        const auto now = std::chrono::steady_clock::now();
        const bool save_now = !save.empty() && result && std::chrono::duration<double>(now - begin).count() > 2.0;
        if (result && ((show && fresh) || save_now)) {
            // The latest frame, which may be a frame or two newer than the detections.
            if (const auto frame = color_frame.GetData()) {
                const cv::Mat image = draw(*frame, *result);
                if (show) cv::imshow("detections", image);
                if (save_now) {
                    cv::imwrite(save, image);
                    std::printf("[test_detections] saved %s\n", save.c_str());
                    save.clear();
                }
            }
        }
        if (show) {
            const int key = cv::waitKey(1);
            if (key == 'q' || key == 27) return;
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        const double sec = std::chrono::duration<double>(now - window).count();
        if (sec >= 1.0 && read > 0) {
            std::printf("[test_detections] captured %.1f fps  detected %.1f fps  hef %.1f ms  "
                        "postprocess %.1f ms  capture->result %.1f ms  |  %zu:",
                        (last_sequence - first_in_window + 1) / sec, read / sec, infer_ms / read,
                        postprocess_ms / read, latency_ms / read, result->items.size());
            for (size_t i = 0; i < result->items.size() && i < 6; ++i) {
                const yoloe::Detection& d = result->items[i];
                std::printf(" %s %.2f [%.0f %.0f %.0f %.0f]", result->class_names[d.class_id].c_str(), d.score,
                            d.x1, d.y1, d.x2, d.y2);
            }
            std::printf("\n");
            first_in_window = last_sequence + 1;
            read = 0;
            infer_ms = postprocess_ms = latency_ms = 0.0;
            window = now;
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    yoloe::CameraCaptureConfig camera_config;
    yoloe::HailoInferenceConfig inference_config;
    yoloe::PostprocessorConfig postprocess_config;
    bool show = false, window = false;
    std::string save;
    std::vector<std::string> classes = {"person"};
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool has_value = i + 1 < argc;
        if (arg == "--show") show = true;
        else if (arg == "--window") window = true;
        else if (arg == "--classes" && has_value) {
            classes.clear();
            std::string list = argv[++i];
            for (size_t begin = 0; begin <= list.size();) {
                size_t end = list.find(',', begin);
                if (end == std::string::npos) end = list.size();
                classes.push_back(list.substr(begin, end - begin));
                begin = end + 1;
            }
        }
        else if (arg == "--save" && has_value) save = argv[++i];
        else if (arg == "--source" && has_value) { camera_config.source = argv[++i]; if (camera_config.source == "rpi") camera_config.source.clear(); }
        else if (arg == "--hef" && has_value) inference_config.hef_path = argv[++i];
        else if (arg == "--score" && has_value) postprocess_config.decoder.score_threshold = std::strtof(argv[++i], nullptr);
        else {
            std::fprintf(stderr, "usage: %s [--classes \"a,b\"] [--window] [--show] [--save out.jpg] "
                                 "[--source SRC] [--hef HEF] [--score T]\n", argv[0]);
            return 1;
        }
    }

    std::signal(SIGINT,  [](int) { g_stop = true; });
    std::signal(SIGTERM, [](int) { g_stop = true; });

    // The classes to detect: from the window, or fixed.
    yoloe::TextInput input;
    LatestBuffer<yoloe::ClassNames> fixed_names;  // stands in for the window
    yoloe::TextInputConfig input_config;
    std::string error;
    if (!yoloe::clean_class_names(classes, input_config.max_classes, &input_config.initial_names, &error)) {
        std::fprintf(stderr, "--classes: %s\n", error.c_str());
        return 1;
    }
    if (window) {
        if (!input.start(input_config)) return 1;
    } else {
        yoloe::ClassNames names;
        names.names = input_config.initial_names;
        fixed_names.SetData(std::move(names));
    }
    yoloe::TextEncoder encoder;
    if (!encoder.start(yoloe::TextEncoderConfig(), window ? input.class_names : fixed_names)) {
        input.stop();
        return 1;
    }

    yoloe::CameraCapture capture;
    yoloe::HailoInference inference;
    yoloe::Postprocessor postprocessor;
    if (!capture.start(camera_config)) return 1;
    if (!inference.start(inference_config, capture.color_frame)) {
        capture.stop();
        return 1;
    }
    if (!postprocessor.start(postprocess_config, inference.hef_output, encoder.text_prompt)) {
        inference.stop();
        capture.stop();
        return 1;
    }

    read_detections(postprocessor.detections, capture.color_frame, show, save);

    // Tear down downstream-first.
    postprocessor.stop();
    inference.stop();
    capture.stop();
    encoder.stop();
    input.stop();
    return 0;
}
