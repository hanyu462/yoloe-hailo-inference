#pragma once

#include "io/camera/color_frame.hpp"

#include <cstdint>

namespace yoloe {

constexpr int kLetterboxPad = 114;  // gray used by YOLO letterboxing

// How a color frame was placed into the square model input. A point (x, y) of
// the model input is ((x - pad_x) / scale, (y - pad_y) / scale) in the frame.
struct LetterboxInfo {
    float scale = 1.0f;  // resized size / original size
    int   pad_x = 0;     // left border, in model-input pixels
    int   pad_y = 0;     // top border, in model-input pixels
};

// BGR8 frame -> RGB8 model input of size x size, written to `dst` (size * size
// * 3 bytes, tightly packed). Aspect ratio kept, long side = size, centered on
// gray. Same geometry as letterbox() in yoloe-hailo-export's optimize stage,
// which prepared the calibration images.
LetterboxInfo letterbox(const ColorFrame& frame, int size, std::uint8_t* dst);

} // namespace yoloe
