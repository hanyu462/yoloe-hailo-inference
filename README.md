# yoloe-hailo-inference

YOLOE inference on a Hailo-8 / Hailo-8L with a Raspberry Pi camera, in C++.
The `.hef` comes from [yoloe-hailo-export](https://github.com/hanyu462/yoloe-hailo-export).

## Dependencies

| Component | Version | Role |
|---|---|---|
| C++ compiler | C++17 (GCC 11.4) | build |
| CMake | 3.18+ | build |
| OpenCV | 4.5.4+ | camera capture (`core`, `videoio`), viewer (`highgui`) |
| GStreamer + `gstreamer1.0-libcamera` | 1.26 | Raspberry Pi camera source (`libcamerasrc`) |
| Qt + `qtbase5-dev` | 5.15 | text prompt window (`Widgets`) |
| libtorch + `libtorch-dev` | 2.6 | text encoder on the CPU (MobileCLIP, text adapter) |
| OpenBLAS + `libopenblas0` | 0.3.29 | makes the text encoder about 4.5x faster than the reference BLAS |
| HailoRT | 4.23.0 | runs the `.hef` on the Hailo device |
| yaml-cpp + `libyaml-cpp-dev` | 0.8 | `config/config.yaml` |

## Usage

```bash
cmake -S . -B build && cmake --build build -j
./build/yoloe-hailo-inference                 # config/config.yaml
./build/yoloe-hailo-inference my.yaml
```
