#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace yoloe {

// Raw color frame as captured (BGR8). Same layout as kist-ext-sensor-io's
// realsense/color_frame.hpp.
struct ColorFrame {
    int width        = 0;
    int height       = 0;
    int stride_bytes = 0;

    std::uint64_t sequence = 0;
    std::int64_t  stamp_ns = 0;
    std::string   frame_id;

    std::vector<std::uint8_t> data;  // BGR8

    bool empty() const { return data.empty(); }
};

} // namespace yoloe
