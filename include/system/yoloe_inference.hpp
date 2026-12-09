#pragma once

#include "common/latest_buffer.hpp"
#include "inference/hailo_inference.hpp"
#include "io/camera/camera_capture.hpp"
#include "io/text/class_names.hpp"
#include "io/text/text_input.hpp"
#include "io/view/detection_view.hpp"
#include "postprocess/detections.hpp"
#include "postprocess/postprocessor.hpp"
#include "text/text_encoder.hpp"

#include <atomic>
#include <string>

namespace yoloe {

// System-level facade — the single owner of the threads, their wiring and
// the startup order. Consumers (the yoloe-hailo-inference binary, an
// embedding repo) call this instead of assembling the modules themselves.
//
//   YoloeInference::instance().start("config/config.yaml");
//     -> TextInput (window, optional)          class_names
//     -> TextEncoder                           class_names -> text_prompt
//     -> CameraCapture                         color_frame
//     -> HailoInference                        color_frame -> hef_output
//     -> Postprocessor                         hef_output + text_prompt -> detections
//     -> DetectionView (window, optional)      color_frame + detections
//
// Every module runs in its own thread and they only share LatestBuffers:
// no thread waits for another. This class is lifecycle only; the data stays
// on the buffers, read through detections() and color_frame().
class YoloeInference {
public:
    static YoloeInference& instance();

    // Full-chain startup. Returns false (with everything already started
    // rolled back) on any failure.
    bool start(const std::string& config_path);

    // Shutdown, downstream first. Idempotent — safe to call after a failed
    // start() or twice.
    void stop();

    // Optional: SIGINT/SIGTERM -> quit_requested() becomes true. The caller's
    // main loop polls it and calls stop(). Not installed by default — an
    // embedding process manages its own signals and calls request_quit().
    void install_signal_handlers();
    void request_quit() { quit_ = true; }
    // Also true once q / Esc was pressed in the result window.
    bool quit_requested() const { return quit_ || view_.closed(); }

    // Data out. Valid for the lifetime of the process; empty until the first result.
    const LatestBuffer<Detections>& detections() const { return postprocessor_.detections; }
    const LatestBuffer<ColorFrame>& color_frame() const { return capture_.color_frame; }

private:
    YoloeInference() = default;

    TextInput                text_input_;
    LatestBuffer<ClassNames> fixed_names_;  // stands in for the window when it is off
    TextEncoder              text_encoder_;
    CameraCapture            capture_;
    HailoInference           inference_;
    Postprocessor            postprocessor_;
    DetectionView            view_;

    // Which stages came up, so stop()/rollback only touches what runs.
    bool text_input_started_{false};
    bool text_encoder_started_{false};
    bool capture_started_{false};
    bool inference_started_{false};
    bool postprocessor_started_{false};
    bool view_started_{false};

    std::atomic<bool> quit_{false};
};

} // namespace yoloe
