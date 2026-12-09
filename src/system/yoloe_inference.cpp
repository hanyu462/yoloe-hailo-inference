#include "system/yoloe_inference.hpp"

#include "common/config.hpp"

#include <csignal>
#include <exception>
#include <iostream>
#include <vector>

namespace yoloe {

YoloeInference& YoloeInference::instance() {
    static YoloeInference inst;
    return inst;
}

bool YoloeInference::start(const std::string& config_path) {
    try {
        Config::instance().load(config_path);
    } catch (const std::exception& e) {
        std::cerr << "[YoloeInference] config load failed: " << e.what() << "\n";
        return false;
    }
    const YAML::Node& root = Config::instance().root();

    CameraCaptureConfig camera;
    HailoInferenceConfig inference;
    TextInputConfig text_input;
    TextEncoderConfig text_encoder;
    PostprocessorConfig postprocess;
    DetectionViewConfig view;
    bool text_window = true, view_window = true;
    try {
        const YAML::Node c = root["camera"];
        read_key(c, "width",  camera.color_width);
        read_key(c, "height", camera.color_height);
        read_key(c, "fps",    camera.color_fps);
        read_key(c, "source", camera.source);
        read_key(c, "loop",   camera.loop);

        const YAML::Node i = root["inference"];
        read_key(i, "hef_path",         inference.hef_path);
        read_key(i, "max_frame_age_ms", inference.max_frame_age_ms);

        const YAML::Node t = root["text"];
        read_key(t, "window",       text_window);
        read_key(t, "classes",      text_input.initial_names);
        read_key(t, "max_classes",  text_input.max_classes);
        read_key(t, "encoder_path", text_encoder.encoder_path);
        read_key(t, "adapter_path", text_encoder.adapter_path);
        read_key(t, "merges_path",  text_encoder.merges_path);
        read_key(t, "num_threads",  text_encoder.num_threads);

        const YAML::Node p = root["postprocess"];
        read_key(p, "head_path",       postprocess.head_path);
        read_key(p, "score_threshold", postprocess.decoder.score_threshold);
        read_key(p, "iou_threshold",   postprocess.decoder.iou_threshold);
        read_key(p, "mask_threshold",  postprocess.decoder.mask_threshold);
        read_key(p, "max_detections",  postprocess.decoder.max_detections);

        read_key(root["view"], "window", view_window);
    } catch (const std::exception& e) {
        std::cerr << "[YoloeInference] bad value in " << config_path << ": " << e.what() << "\n";
        return false;
    }

    // ── text prompt: class names -> text embeddings ─────────────
    // The window comes first: it creates the Qt application the result
    // window then shares.
    if (text_window) {
        if (!text_input_.start(text_input)) {
            stop();
            return false;
        }
        text_input_started_ = true;
    } else {
        ClassNames names;
        std::string error;
        if (!clean_class_names(text_input.initial_names, text_input.max_classes, &names.names, &error)) {
            std::cerr << "[YoloeInference] text.classes: " << error << "\n";
            stop();
            return false;
        }
        fixed_names_.SetData(std::move(names));
    }
    if (!text_encoder_.start(text_encoder, text_window ? text_input_.class_names : fixed_names_)) {
        stop();
        return false;
    }
    text_encoder_started_ = true;

    // ── image: camera -> HEF -> detections ──────────────────────
    if (!capture_.start(camera)) {
        stop();
        return false;
    }
    capture_started_ = true;

    if (!inference_.start(inference, capture_.color_frame)) {
        stop();
        return false;
    }
    inference_started_ = true;

    if (!postprocessor_.start(postprocess, inference_.hef_output, text_encoder_.text_prompt)) {
        stop();
        return false;
    }
    postprocessor_started_ = true;

    // ── result window ───────────────────────────────────────────
    if (view_window) {
        if (!view_.start(view, postprocessor_.detections, capture_.color_frame)) {
            stop();
            return false;
        }
        view_started_ = true;
    }

    std::cout << "[YoloeInference] started\n";
    return true;
}

void YoloeInference::stop() {
    // Downstream first: a reader stops before the buffer it reads goes quiet.
    if (view_started_) {
        view_.stop();
        view_started_ = false;
    }
    if (postprocessor_started_) {
        postprocessor_.stop();
        postprocessor_started_ = false;
    }
    if (inference_started_) {
        inference_.stop();
        inference_started_ = false;
    }
    if (capture_started_) {
        capture_.stop();
        capture_started_ = false;
    }
    if (text_encoder_started_) {
        text_encoder_.stop();
        text_encoder_started_ = false;
    }
    if (text_input_started_) {
        text_input_.stop();
        text_input_started_ = false;
    }
}

void YoloeInference::install_signal_handlers() {
    const auto handler = [](int) { YoloeInference::instance().request_quit(); };
    std::signal(SIGINT, handler);
    std::signal(SIGTERM, handler);
}

} // namespace yoloe
