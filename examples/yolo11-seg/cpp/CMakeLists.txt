cmake_minimum_required(VERSION 3.18)
project(rknn_yolo11_seg_demo LANGUAGES CXX)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs dnn)
set(RKNN_SDK_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../3rdparty/rknpu2")
set(SDK_UTILS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../utils")
find_library(RKNNRT_LIBRARY NAMES rknnrt
    PATHS "${RKNN_SDK_DIR}/Linux/aarch64"
    REQUIRED
)

add_executable(rknn_yolo11_seg_demo main.cc postprocess.cc "${SDK_UTILS_DIR}/rknn_segmentation.cc")
target_compile_features(rknn_yolo11_seg_demo PRIVATE cxx_std_17)
target_include_directories(rknn_yolo11_seg_demo PRIVATE "${RKNN_SDK_DIR}/include" "${SDK_UTILS_DIR}")
target_link_libraries(rknn_yolo11_seg_demo PRIVATE "${RKNNRT_LIBRARY}" ${OpenCV_LIBS})

install(TARGETS rknn_yolo11_seg_demo RUNTIME DESTINATION .)
