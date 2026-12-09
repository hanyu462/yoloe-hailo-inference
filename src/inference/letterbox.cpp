#include "inference/letterbox.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>

namespace yoloe {

LetterboxInfo letterbox(const ColorFrame& frame, int size, std::uint8_t* dst) {
    LetterboxInfo info;
    info.scale = static_cast<float>(size) / std::max(frame.width, frame.height);
    const int width  = std::max(1, static_cast<int>(std::lround(frame.width * info.scale)));
    const int height = std::max(1, static_cast<int>(std::lround(frame.height * info.scale)));
    info.pad_x = (size - width) / 2;
    info.pad_y = (size - height) / 2;

    // Both Mats wrap existing memory: no copy of the frame, output lands in dst.
    const cv::Mat bgr(frame.height, frame.width, CV_8UC3,
                      const_cast<std::uint8_t*>(frame.data.data()), frame.stride_bytes);
    cv::Mat canvas(size, size, CV_8UC3, dst);
    canvas.setTo(cv::Scalar(kLetterboxPad, kLetterboxPad, kLetterboxPad));
    cv::Mat inside = canvas(cv::Rect(info.pad_x, info.pad_y, width, height));
    cv::resize(bgr, inside, inside.size(), 0, 0, cv::INTER_LINEAR);
    cv::cvtColor(inside, inside, cv::COLOR_BGR2RGB);
    return info;
}

} // namespace yoloe
