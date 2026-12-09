#include "inference/hailo_inference.hpp"

#include <hailo/hailort.hpp>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <unistd.h>
#include <vector>

namespace yoloe {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Page-aligned memory: HailoRT hands such buffers to the driver without a copy.
struct AlignedBuffer {
    std::uint8_t* data = nullptr;
    size_t        size = 0;

    explicit AlignedBuffer(size_t bytes) : size(bytes) {
        const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        const size_t rounded = (bytes + page - 1) / page * page;
        data = static_cast<std::uint8_t*>(std::aligned_alloc(page, rounded));
    }
    ~AlignedBuffer() { std::free(data); }
    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;
};

// Position of a HEF output inside HefOutput. HEF output names ("conv63") and
// their order differ from model to model, so outputs are recognized by shape.
struct Slot {
    enum Branch { kBox, kEmbedding, kMaskCoeff, kProto };
    Branch branch = kBox;
    int    level  = 0;
};

Tensor* slot(HefOutput& out, const Slot& s) {
    switch (s.branch) {
        case Slot::kBox:       return &out.levels[s.level].box;
        case Slot::kEmbedding: return &out.levels[s.level].embedding;
        case Slot::kMaskCoeff: return &out.levels[s.level].mask_coeff;
        default:               return &out.proto;
    }
}

// Shape -> slot. False if the output does not belong to a YOLOE head.
bool classify(const Tensor& t, int input_size, Slot* s) {
    if (t.height != t.width || t.height <= 0 || input_size % t.height != 0) return false;
    const int stride = input_size / t.height;
    if (stride == kProtoStride && t.channels == kMaskChannels) {
        s->branch = Slot::kProto;
        return true;
    }
    for (int level = 0; level < kNumLevels; ++level) {
        if (stride != kStrides[level]) continue;
        s->level  = level;
        s->branch = t.channels == kEmbedChannels ? Slot::kEmbedding
                  : t.channels == kMaskChannels  ? Slot::kMaskCoeff
                  : Slot::kBox;
        return true;
    }
    return false;
}

}  // namespace

struct HailoInference::Device {
    std::unique_ptr<hailort::VDevice>     vdevice;
    std::shared_ptr<hailort::InferModel>  model;
    hailort::ConfiguredInferModel         configured;
    hailort::ConfiguredInferModel::Bindings bindings;

    int input_size = 0;  // the model input is input_size x input_size x 3
    std::unique_ptr<AlignedBuffer>              input;
    std::vector<std::unique_ptr<AlignedBuffer>> outputs;
    // Where each HEF output goes: outputs[i] is copied to *slot(layout, slots[i]).
    HefOutput                                  layout;  // shapes and quantization; data empty
    std::vector<Slot>                           slots;
};

HailoInference::HailoInference() = default;
HailoInference::~HailoInference() { stop(); }

bool HailoInference::start(const HailoInferenceConfig& config,
                           const LatestBuffer<ColorFrame>& color_frame) {
    if (running_) return true;
    stop();
    config_      = config;
    color_frame_ = &color_frame;

    auto device = std::make_unique<Device>();
    try {
        auto vdevice = hailort::VDevice::create();
        if (!vdevice) throw hailort::hailort_error(vdevice.status(), "VDevice::create");
        device->vdevice = vdevice.release();

        auto model = device->vdevice->create_infer_model(config_.hef_path);
        if (!model) throw hailort::hailort_error(model.status(), "create_infer_model");
        device->model = model.release();
        device->model->set_batch_size(1);

        // Input: one RGB8 image. Outputs: kept quantized (uint8); the consumer
        // dequantizes only what it needs.
        auto input = device->model->input();
        if (!input) throw hailort::hailort_error(input.status(), "input");
        const hailo_3d_image_shape_t in_shape = input->shape();
        if (in_shape.height != in_shape.width || in_shape.features != 3) {
            std::cerr << "[HailoInference] unexpected input shape " << in_shape.height << "x"
                      << in_shape.width << "x" << in_shape.features << "\n";
            return false;
        }
        input->set_format_type(HAILO_FORMAT_TYPE_UINT8);
        device->input_size = static_cast<int>(in_shape.height);
        const std::string input_name = input->name();
        const size_t input_bytes = input->get_frame_size();

        for (const std::string& name : device->model->get_output_names()) {
            auto out = device->model->output(name);
            if (!out) throw hailort::hailort_error(out.status(), "output");
            out->set_format_type(HAILO_FORMAT_TYPE_UINT8);
        }

        auto configured = device->model->configure();
        if (!configured) throw hailort::hailort_error(configured.status(), "configure");
        device->configured = configured.release();

        auto bindings = device->configured.create_bindings();
        if (!bindings) throw hailort::hailort_error(bindings.status(), "create_bindings");
        device->bindings = bindings.release();

        device->input = std::make_unique<AlignedBuffer>(input_bytes);
        auto status = device->bindings.input(input_name)->set_buffer(
            hailort::MemoryView(device->input->data, input_bytes));
        if (status != HAILO_SUCCESS) throw hailort::hailort_error(status, "input set_buffer");

        for (const auto& out : device->model->outputs()) {
            const hailo_3d_image_shape_t shape = out.shape();
            const auto quant = out.get_quant_infos();
            Tensor tensor;
            tensor.height   = static_cast<int>(shape.height);
            tensor.width    = static_cast<int>(shape.width);
            tensor.channels = static_cast<int>(shape.features);
            if (!quant.empty()) {
                tensor.qp_scale = quant[0].qp_scale;
                tensor.qp_zp    = quant[0].qp_zp;
            }
            const size_t bytes = out.get_frame_size();
            Slot s;
            if (bytes != static_cast<size_t>(tensor.height) * tensor.width * tensor.channels ||
                !classify(tensor, device->input_size, &s) || slot(device->layout, s)->channels != 0) {
                std::cerr << "[HailoInference] unexpected output " << out.name() << " "
                          << tensor.height << "x" << tensor.width << "x" << tensor.channels
                          << " — not a YOLOE head output\n";
                return false;
            }
            device->outputs.push_back(std::make_unique<AlignedBuffer>(bytes));
            status = device->bindings.output(out.name())->set_buffer(
                hailort::MemoryView(device->outputs.back()->data, bytes));
            if (status != HAILO_SUCCESS) throw hailort::hailort_error(status, "output set_buffer");
            *slot(device->layout, s) = std::move(tensor);
            device->slots.push_back(s);
        }

        // Every level needs a box and an embedding; masks are all or nothing.
        bool complete = true;
        const bool masks = device->layout.proto.channels != 0;
        for (int level = 0; level < kNumLevels; ++level) {
            HeadLevel& l = device->layout.levels[level];
            l.stride = kStrides[level];
            complete = complete && l.box.channels != 0 && l.embedding.channels != 0 &&
                       (l.mask_coeff.channels != 0) == masks;
        }
        if (!complete) {
            std::cerr << "[HailoInference] the HEF does not have the outputs of a YOLOE head "
                         "(box + embedding per level, optionally mask coefficients + proto)\n";
            return false;
        }
    } catch (const std::exception& e) {
        std::cerr << "[HailoInference] start failed: " << e.what()
                  << "\n  Check the HEF path and that the Hailo device is present (/dev/hailo0).\n";
        return false;
    }

    device_   = std::move(device);
    inferred_ = 0;
    running_  = true;
    worker_   = std::thread(&HailoInference::run, this);
    std::cout << "[HailoInference] started " << config_.hef_path << "  input "
              << device_->input_size << "x" << device_->input_size << "  outputs "
              << device_->slots.size() << (device_->layout.proto.channels ? "  (segmentation)" : "  (detection)")
              << "\n";
    return true;
}

void HailoInference::stop() {
    running_ = false;
    if (worker_.joinable())
        worker_.join();
    device_.reset();
}

void HailoInference::run() {
    bool has_inferred = false;
    uint64_t last_sequence = 0;

    while (running_) {
        const auto stamped = color_frame_->GetDataWithTime();
        const auto& frame = stamped.data;
        const bool fresh = frame && !frame->empty() &&
                           (!has_inferred || frame->sequence != last_sequence) &&
                           stamped.GetAgeMs() <= config_.max_frame_age_ms;
        if (!fresh) {
            // Nothing new yet. The camera delivers a frame every ~33 ms; a 1 ms
            // poll adds at most that much latency and never blocks the writer.
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }
        has_inferred  = true;
        last_sequence = frame->sequence;

        HefOutput result = device_->layout;
        result.sequence     = frame->sequence;
        result.stamp_ns     = frame->stamp_ns;
        result.image_width  = frame->width;
        result.image_height = frame->height;

        auto t = Clock::now();
        result.letterbox = letterbox(*frame, device_->input_size, device_->input->data);
        result.preprocess_ms = ms_since(t);

        t = Clock::now();
        const hailo_status status = device_->configured.run(device_->bindings, std::chrono::milliseconds(1000));
        result.infer_ms = ms_since(t);
        if (status != HAILO_SUCCESS) {
            // Same policy as the camera: log and stop; `hef_output` then goes stale.
            std::cerr << "[HailoInference] inference stopped: run failed with status " << status << "\n";
            running_ = false;
            break;
        }

        for (size_t i = 0; i < device_->slots.size(); ++i)
            slot(result, device_->slots[i])->data.assign(
                device_->outputs[i]->data, device_->outputs[i]->data + device_->outputs[i]->size);
        hef_output.SetData(std::move(result));
        inferred_.fetch_add(1);
    }
}

} // namespace yoloe
