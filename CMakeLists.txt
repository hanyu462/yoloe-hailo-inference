cmake_minimum_required(VERSION 3.18)
project(yoloe_hailo_inference CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio highgui)
find_package(Threads REQUIRED)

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
target_link_libraries(postprocess PUBLIC Threads::Threads)
# The class scores are one long dot product per cell and class: let the
# compiler vectorize it (reordering float additions is fine here).
set_source_files_properties(src/postprocess/decoder.cpp PROPERTIES COMPILE_OPTIONS "-O3;-ffast-math")

# ─── test runners ─────────────────────────────────────────────────────────────
add_executable(test_camera_capture test/test_camera_capture.cpp)
target_link_libraries(test_camera_capture PRIVATE camera_capture)

add_executable(test_camera_view test/test_camera_view.cpp)
target_link_libraries(test_camera_view PRIVATE camera_capture ${OpenCV_LIBS})

if(Qt5_FOUND)
    add_executable(test_text_input test/test_text_input.cpp)
    target_link_libraries(test_text_input PRIVATE text_input)
endif()

if(HailoRT_FOUND)
    add_executable(test_hailo_inference test/test_hailo_inference.cpp)
    target_link_libraries(test_hailo_inference PRIVATE camera_capture hailo_inference)

    add_executable(test_detections test/test_detections.cpp)
    target_link_libraries(test_detections PRIVATE camera_capture hailo_inference postprocess ${OpenCV_LIBS})
endif()
