// Main entry: YOLOE on the Hailo device with the Raspberry Pi camera.
//
// All wiring lives in YoloeInference; this binary only runs the lifecycle:
// start -> wait for Ctrl+C (or q / Esc in the result window) -> stop.
// While it waits it prints one status line every few seconds.
//   ./build/yoloe-hailo-inference [config]      (default config/config.yaml)
// Paths in the config are relative to the working directory: run from the repo root.

#include "system/yoloe_inference.hpp"

#include <chrono>
#include <cstdio>
#include <string>
#include <thread>

namespace {

constexpr double kStatusPeriodS = 5.0;

// One line from the detections buffer: how fresh it is and what it holds.
void print_status(const LatestBuffer<yoloe::Detections>& detections, uint64_t* last_sequence) {
    const auto stamped = detections.GetDataWithTime();
    if (!stamped.HasData()) {
        std::printf("[yoloe] no detections yet\n");
        return;
    }
    const yoloe::Detections& d = *stamped.data;
    std::printf("[yoloe] %.1f fps  hef %.1f ms  postprocess %.1f ms  age %.0f ms  |  %zu:",
                static_cast<double>(d.sequence - *last_sequence) / kStatusPeriodS, d.infer_ms,
                d.postprocess_ms, stamped.GetAgeMs(), d.items.size());
    for (size_t i = 0; i < d.items.size() && i < 6; ++i)
        std::printf(" %s %.2f", d.class_names[d.items[i].class_id].c_str(), d.items[i].score);
    std::printf("\n");
    *last_sequence = d.sequence;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    const std::string config_path = (argc >= 2) ? argv[1] : "config/config.yaml";

    auto& sys = yoloe::YoloeInference::instance();
    sys.install_signal_handlers();

    if (!sys.start(config_path))
        return 1;

    uint64_t last_sequence = 0;
    auto next_status = std::chrono::steady_clock::now() + std::chrono::duration<double>(kStatusPeriodS);
    while (!sys.quit_requested()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        if (std::chrono::steady_clock::now() >= next_status) {
            print_status(sys.detections(), &last_sequence);
            next_status += std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                std::chrono::duration<double>(kStatusPeriodS));
        }
    }

    std::printf("\nStopping...\n");
    sys.stop();
    return 0;
}
