#pragma once

#include "common/latest_buffer.hpp"
#include "inference/hef_output.hpp"
#include "io/camera/color_frame.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>

namespace yoloe {

struct HailoInferenceConfig {
    // Relative to the working directory: run from the repo root.
    std::string hef_path = "model/hef/yoloe-26s.hef";

    // A frame older than this is not worth inferring on (the camera stalled):
    // skipped until a fresh one arrives.
    double max_frame_age_ms = 500.0;
};

// Inference (Thread). Owns a worker that takes the latest ColorFrame from the
// camera buffer, letterboxes it, runs the HEF on the Hailo device and writes
// its quantized outputs, sorted by branch and level, to `hef_output`. It reads the buffer at its own pace:
// each frame is inferred at most once, frames that arrive while the device is
// busy are skipped, and the camera thread is never made to wait.
class HailoInference {
public:
    HailoInference();
    ~HailoInference();

    // `color_frame` must outlive this object (it is only read).
    bool start(const HailoInferenceConfig& config, const LatestBuffer<ColorFrame>& color_frame);
    void stop();

    // Inferences completed so far (monotonic).
    uint64_t inferred() const { return inferred_; }

    LatestBuffer<HefOutput> hef_output;

private:
    struct Device;  // HailoRT objects and I/O buffers, kept out of this header
    void run();

    HailoInferenceConfig            config_;
    const LatestBuffer<ColorFrame>* color_frame_ = nullptr;
    std::unique_ptr<Device>         device_;
    std::atomic<bool>               running_{false};
    std::atomic<uint64_t>           inferred_{0};
    std::thread                     worker_;
};

} // namespace yoloe
