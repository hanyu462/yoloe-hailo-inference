cmake_minimum_required(VERSION 3.18)
project(yoloe_hailo_inference CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV REQUIRED COMPONENTS core videoio highgui)
find_package(Threads REQUIRED)

# ─── io/camera ────────────────────────────────────────────────────────────────
# One class per thread: CameraCapture (Raspberry Pi camera -> color_frame).
add_library(camera_capture STATIC src/io/camera/camera_capture.cpp)
target_include_directories(camera_capture PUBLIC include)
target_link_libraries(camera_capture PUBLIC Threads::Threads PRIVATE ${OpenCV_LIBS})

# ─── test runners ─────────────────────────────────────────────────────────────
add_executable(test_camera_capture test/test_camera_capture.cpp)
target_link_libraries(test_camera_capture PRIVATE camera_capture)

add_executable(test_camera_view test/test_camera_view.cpp)
target_link_libraries(test_camera_view PRIVATE camera_capture ${OpenCV_LIBS})
