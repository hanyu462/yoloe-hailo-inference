cmake_minimum_required(VERSION 3.18)
project(yoloe_hailo_inference CXX)  # AGPL-3.0, see LICENSE

if(NOT CMAKE_CXX_STANDARD)
    set(CMAKE_CXX_STANDARD 17)  # a newer libtorch may need -DCMAKE_CXX_STANDARD=20
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio highgui)
find_package(Threads REQUIRED)
find_package(yaml-cpp QUIET)
# yaml-cpp 0.8 names its target yaml-cpp::yaml-cpp, older releases yaml-cpp.
if(TARGET yaml-cpp::yaml-cpp)
    set(YAML_CPP_TARGET yaml-cpp::yaml-cpp)
else()
    set(YAML_CPP_TARGET yaml-cpp)
endif()

# ─── io/camera ────────────────────────────────────────────────────────────────
# One class per thread: CameraCapture (Raspberry Pi camera -> color_frame).
add_library(camera_capture STATIC src/io/camera/camera_capture.cpp)
target_include_directories(camera_capture PUBLIC include)
target_link_libraries(camera_capture PUBLIC Threads::Threads PRIVATE ${OpenCV_LIBS})

# ─── io/text ──────────────────────────────────────────────────────────────────
# TextInput (Thread): a Qt window to type the classes to detect -> class_names.
# Built only where the Qt 5 development files are installed (qtbase5-dev).
find_package(Qt5 QUIET COMPONENTS Widgets)
if(Qt5_FOUND)
    add_library(text_input STATIC src/io/text/text_input.cpp)
    target_include_directories(text_input PUBLIC include)
    target_link_libraries(text_input PUBLIC Threads::Threads PRIVATE Qt5::Widgets)
else()
    message(STATUS "Qt 5 not found — text_input and its test runner are skipped")
endif()

# ─── io/view ──────────────────────────────────────────────────────────────────
# DetectionView (Thread): color_frame + detections -> window.
add_library(detection_view STATIC src/io/view/detection_view.cpp)
target_include_directories(detection_view PUBLIC include)
target_link_libraries(detection_view PUBLIC Threads::Threads ${OpenCV_LIBS})

# ─── text ─────────────────────────────────────────────────────────────────────
# ClipTokenizer: class name -> token ids (plain C++). TextEncoder (Thread):
# class_names -> MobileCLIP text encoder + text adapter -> text_prompt, on the
# CPU with libtorch. Built only where libtorch is installed (libtorch-dev).
add_library(clip_tokenizer STATIC src/text/clip_tokenizer.cpp)
target_include_directories(clip_tokenizer PUBLIC include)

find_package(Torch QUIET)
if(Torch_FOUND)
    add_library(text_encoder STATIC src/text/text_encoder.cpp)
    target_include_directories(text_encoder PUBLIC include)
    target_link_libraries(text_encoder PUBLIC Threads::Threads PRIVATE clip_tokenizer ${TORCH_LIBRARIES})
else()
    message(STATUS "libtorch not found — text_encoder and its test runner are skipped")
endif()

# ─── inference ────────────────────────────────────────────────────────────────
# letterbox: color_frame -> model input. HailoInference (Thread): color_frame ->
# HEF on the Hailo device -> output. The Hailo part is built only where HailoRT
# is installed (the device), so the rest still builds on a workstation.
add_library(letterbox STATIC src/inference/letterbox.cpp)
target_include_directories(letterbox PUBLIC include)
target_link_libraries(letterbox PRIVATE ${OpenCV_LIBS})

find_package(HailoRT QUIET)
if(HailoRT_FOUND)
    add_library(hailo_inference STATIC src/inference/hailo_inference.cpp)
    target_include_directories(hailo_inference PUBLIC include)
    target_link_libraries(hailo_inference PUBLIC letterbox Threads::Threads PRIVATE HailoRT::libhailort)
else()
    message(STATUS "HailoRT not found — hailo_inference and its test runner are skipped")
endif()

# ─── postprocess ──────────────────────────────────────────────────────────────
# Decoder: the part of the model below the HEF + NMS + masks, plain CPU code
# with no device dependency. Postprocessor (Thread): hef_output -> detections.
add_library(postprocess STATIC
    src/postprocess/text_prompt.cpp
    src/postprocess/decoder.cpp
    src/postprocess/postprocessor.cpp)
target_include_directories(postprocess PUBLIC include)
target_link_libraries(postprocess PUBLIC Threads::Threads)  # text_prompt.hpp is header-only
# The class scores are one long dot product per cell and class: let the
# compiler vectorize it (reordering float additions is fine here).
set_source_files_properties(src/postprocess/decoder.cpp PROPERTIES COMPILE_OPTIONS "-O3;-ffast-math")

# ─── yoloe_inference (system facade — the external C++ API) + main ─────────────
# Starts every thread and wires the buffers, from config/config.yaml. Needs all
# of: the Hailo device, the text prompt window, the text encoder and yaml-cpp.
# Target stays `yoloe` (the library target owns the yoloe_inference name);
# OUTPUT_NAME makes the binary build/yoloe-hailo-inference to match the repo.
if(HailoRT_FOUND AND Qt5_FOUND AND Torch_FOUND AND yaml-cpp_FOUND)
    add_library(yoloe_inference STATIC src/system/yoloe_inference.cpp)
    target_include_directories(yoloe_inference PUBLIC include)
    target_link_libraries(yoloe_inference PUBLIC
        camera_capture hailo_inference postprocess text_input text_encoder detection_view ${YAML_CPP_TARGET})

    add_executable(yoloe src/main.cpp)
    target_link_libraries(yoloe PRIVATE yoloe_inference)
    set_target_properties(yoloe PROPERTIES OUTPUT_NAME yoloe-hailo-inference)
else()
    message(STATUS "HailoRT, Qt 5, libtorch or yaml-cpp not found — the main binary is skipped")
endif()

# ─── test runners ─────────────────────────────────────────────────────────────
add_executable(test_camera_capture test/test_camera_capture.cpp)
target_link_libraries(test_camera_capture PRIVATE camera_capture)

add_executable(test_camera_view test/test_camera_view.cpp)
target_link_libraries(test_camera_view PRIVATE camera_capture ${OpenCV_LIBS})

if(Qt5_FOUND)
    add_executable(test_text_input test/test_text_input.cpp)
    target_link_libraries(test_text_input PRIVATE text_input)
endif()

if(Qt5_FOUND AND Torch_FOUND)
    add_executable(test_text_encoder test/test_text_encoder.cpp)
    target_link_libraries(test_text_encoder PRIVATE text_input text_encoder)
endif()

if(HailoRT_FOUND)
    add_executable(test_hailo_inference test/test_hailo_inference.cpp)
    target_link_libraries(test_hailo_inference PRIVATE camera_capture hailo_inference)

endif()

# The whole pipeline needs all three: the Hailo device, the text prompt window and the text encoder.
if(HailoRT_FOUND AND Qt5_FOUND AND Torch_FOUND)
    add_executable(test_detections test/test_detections.cpp)
    target_link_libraries(test_detections PRIVATE
        camera_capture hailo_inference postprocess text_input text_encoder detection_view)
endif()
