# yoloe-hailo-inference

YOLOE inference on a Hailo-8 / Hailo-8L with a Raspberry Pi camera, in C++.
The `.hef` comes from [yoloe-hailo-export](https://github.com/hanyu462/yoloe-hailo-export).

## Dependencies

| Component | Version | Role |
|---|---|---|
| C++ compiler | C++17 (GCC 11.4) | build |
| CMake | 3.18+ | build |
| OpenCV | 4.5.4 | camera capture (`core`, `videoio`) |
| GStreamer + `libcamerasrc` | 1.x | Raspberry Pi camera source |
