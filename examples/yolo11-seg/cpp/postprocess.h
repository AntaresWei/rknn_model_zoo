#pragma once

#include "rknn_segmentation.h"

#include <array>
#include <vector>

namespace yolo11_seg {

inline constexpr int kDflBins = 16;
inline constexpr std::array<const char*, 4> kClassNames{
    "gun", "inner_cover", "tank_cover", "tank_hole",
};

struct Prediction {
    cv::Vec4f box;  // xyxy coordinates in the source image
    int class_id;
    int candidate_index;
    float score;
};

std::vector<Prediction> decode_predictions(const float* regression, const float* scores,
                                           const cv::Rect& content, cv::Size image_size,
                                           float confidence, float iou);

}  // namespace yolo11_seg
