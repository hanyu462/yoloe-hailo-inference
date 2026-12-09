# yoloe-hailo-inference

YOLOE (text prompt, segmentation) on a Hailo-8 / Hailo-8L with a Raspberry Pi camera, in C++.
The `.hef` comes from [yoloe-hailo-export](https://github.com/hanyu462/yoloe-hailo-export).

## Demo

https://github.com/user-attachments/assets/873c17a6-293f-4d47-9c4a-ba6d56ede195

Played at 1.15x. Sample video: [intel-iot-devkit/sample-videos](https://github.com/intel-iot-devkit/sample-videos) (CC BY 4.0).

## Dependencies

| Component | Version | Role |
|---|---|---|
| C++ compiler | C++17 (GCC 14) | build |
| CMake | 3.18+ | build |
| HailoRT | 4.23.0 | runs the `.hef` on the Hailo device |
| OpenCV | 4.10 | camera capture (`videoio`), letterbox (`imgproc`), result window (`highgui`) |
| GStreamer + `gstreamer1.0-libcamera` | 1.26 | Raspberry Pi camera source (`libcamerasrc`) |
| Qt + `qtbase5-dev` | 5.15 | text prompt window (`Widgets`) |
| libtorch + `libtorch-dev` | 2.6 | text encoder on the CPU (MobileCLIP, text adapter) |
| OpenBLAS + `libopenblas0` | 0.3.29 | makes the text encoder about 4.5x faster than the reference BLAS |
| yaml-cpp + `libyaml-cpp-dev` | 0.8 | `config/config.yaml` |

## Installation

#### 1. Clone Repository

```bash
git clone https://github.com/hanyu462/yoloe-hailo-inference.git
cd yoloe-hailo-inference
```

All following steps run from the repository root.

#### 2. Install the packages

```bash
sudo apt install hailo-all libopencv-dev gstreamer1.0-libcamera \
    qtbase5-dev libtorch-dev libopenblas0 libyaml-cpp-dev
```

#### 3. Model files

```bash
HF=https://huggingface.co/Hanyu462/yoloe-hailo/resolve/main
wget -P model/hef $HF/hef/yoloe-26s.hef $HF/hef/yoloe-26s-head.txt
wget -P model/text $HF/text/yoloe-26s-text.ts
wget -P model/text https://github.com/ultralytics/assets/releases/download/v8.4.0/mobileclip2_b.ts
curl -sL https://github.com/openai/CLIP/raw/main/clip/bpe_simple_vocab_16e6.txt.gz \
    | gunzip | sed -n '2,48895p' > model/text/clip_bpe_merges.txt
```

```
model/hef/yoloe-26s.hef            # backbone, neck, head branches (Hailo-8)
model/hef/yoloe-26s-head.txt       # class head constants
model/text/yoloe-26s-text.ts       # text adapter
model/text/mobileclip2_b.ts        # MobileCLIP text encoder
model/text/clip_bpe_merges.txt     # tokenizer vocabulary
```

#### 4. Build

```bash
cmake -S . -B build && cmake --build build -j
```

## Usage

#### Configuration

`config/config.yaml`; every key is optional.

```yaml
camera:      { width: 1280, height: 720, fps: 30, source: "" }   # source: video file instead of the camera
text:        { window: true, classes: [person] }                 # window: false = fixed classes
postprocess: { score_threshold: 0.25 }
view:        { window: true }                                    # false = no result window
```

#### Run

```bash
./build/yoloe-hailo-inference                 # config/config.yaml
./build/yoloe-hailo-inference my.yaml
```

Type the classes in the text prompt window and press Enter. `q` / `Esc` in the result window or `Ctrl-C` stops.
## License

[AGPL-3.0](LICENSE). The post-processing follows the model head of [Ultralytics](https://github.com/ultralytics/ultralytics) and [YOLOE](https://github.com/THU-MIG/yoloe), both AGPL-3.0.

| Component | License | Note |
|---|---|---|
| YOLOE model files ([Hanyu462/yoloe-hailo](https://huggingface.co/Hanyu462/yoloe-hailo)) | AGPL-3.0 | derived from the Ultralytics checkpoint |
| MobileCLIP2 text encoder (`mobileclip2_b.ts`) | Apple ML Research Model License | research purposes only, no commercial use; not distributed here |
| CLIP tokenizer vocabulary | MIT (OpenAI) | not distributed here |
| HailoRT | MIT | |
| OpenCV / Qt / libtorch / OpenBLAS / yaml-cpp | Apache-2.0 / LGPL-3.0 / BSD-3-Clause / BSD-3-Clause / MIT | linked, not distributed here |
