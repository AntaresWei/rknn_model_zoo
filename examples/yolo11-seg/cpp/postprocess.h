#pragma once

#include <opencv2/core.hpp>

#include <array>
#include <vector>

namespace yolo11_seg {

inline constexpr int kInputSize = 640;
inline constexpr std::array<int, 3> kStrides{8, 16, 32};
inline constexpr int kCandidateCount = [] {
    int count = 0;
    for (int stride : kStrides) {
        const int grid = kInputSize / stride;
        count += grid * grid;
    }
    return count;
}();
inline constexpr int kDflBins = 16;
inline constexpr int kMaskChannels = 32;
inline constexpr int kMaskSize = 160;
inline constexpr std::array<const char*, 4> kClassNames{
    "gun", "inner_cover", "tank_cover", "tank_hole",
};

struct Prediction {
    cv::Vec4f box;  // xyxy coordinates in the source image
    int class_id;
    int candidate_index;
    float score;
};

cv::Mat prepare_input(const cv::Mat& image, cv::Rect& content);
std::vector<Prediction> decode_predictions(const float* regression, const float* scores,
                                           const cv::Rect& content, cv::Size image_size,
                                           float confidence, float iou);
cv::Mat reconstruct_mask(const Prediction& prediction, const float* coefficients,
                         const float* prototypes, const cv::Rect& content, cv::Size image_size);

}  // namespace yolo11_seg
