cmake_minimum_required(VERSION 3.18)
project(rknn_yolo26_seg_demo LANGUAGES CXX)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
set(RKNN_SDK_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../3rdparty/rknpu2")
set(SDK_UTILS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../utils")
find_library(RKNNRT_LIBRARY NAMES rknnrt
    PATHS "${RKNN_SDK_DIR}/Linux/aarch64"
    REQUIRED
)

# Build in the shared COCO class order so the executable needs no label file at runtime.
set(COCO_LABEL_FILE "${CMAKE_CURRENT_SOURCE_DIR}/../../yolo26/model/coco_80_labels_list.txt")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${COCO_LABEL_FILE}")
file(STRINGS "${COCO_LABEL_FILE}" COCO_LABELS REGEX ".+")
list(LENGTH COCO_LABELS COCO_CLASS_COUNT)
if(NOT COCO_CLASS_COUNT EQUAL 80)
    message(FATAL_ERROR "Expected 80 COCO labels in ${COCO_LABEL_FILE}")
endif()
string(JOIN "\", \"" COCO_LABELS_CPP ${COCO_LABELS})
file(CONFIGURE OUTPUT coco_labels.h CONTENT [=[
#pragma once
#include <array>
inline constexpr std::array<const char*, @COCO_CLASS_COUNT@> kCocoLabels{"@COCO_LABELS_CPP@"};
]=] @ONLY)

add_executable(rknn_yolo26_seg_demo main.cc "${SDK_UTILS_DIR}/rknn_segmentation.cc")
target_compile_features(rknn_yolo26_seg_demo PRIVATE cxx_std_17)
target_include_directories(rknn_yolo26_seg_demo PRIVATE
    "${RKNN_SDK_DIR}/include" "${SDK_UTILS_DIR}" "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(rknn_yolo26_seg_demo PRIVATE "${RKNNRT_LIBRARY}" ${OpenCV_LIBS})

install(TARGETS rknn_yolo26_seg_demo RUNTIME DESTINATION .)
