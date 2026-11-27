#pragma once

#include "rknn_api.h"

#include <opencv2/core.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace rknn_segmentation {

inline constexpr int kInputSize = 640;
inline constexpr std::array<int, 3> kStrides{8, 16, 32};
inline constexpr int kCandidateCount = 8400;
inline constexpr int kMaskChannels = 32;
inline constexpr int kMaskSize = 160;

struct Options {
    std::filesystem::path model, image, output;
    float confidence = 0.25f;
    float iou = 0.45f;
};

Options parse_options(int argc, char* argv[], bool use_nms);
void save_image(const std::filesystem::path& path, const cv::Mat& image);
cv::Mat prepare_input(const cv::Mat& image, cv::Rect& content);
cv::Vec4f scale_box(cv::Vec4f box, const cv::Rect& content, cv::Size image_size);
cv::Mat reconstruct_mask(const cv::Vec4f& box, const float* coefficients,
                         std::size_t coefficient_stride, const float* prototypes,
                         const cv::Rect& content, cv::Size image_size);
void draw_instance(cv::Mat& image, const cv::Vec4f& box, const cv::Mat& mask,
                   const cv::Scalar& color, const std::string& label);

using Shape = std::vector<uint32_t>;
using OutputShapes = std::vector<Shape>;

class RknnModel {
public:
    explicit RknnModel(std::string path);
    ~RknnModel();
    RknnModel(const RknnModel&) = delete;
    RknnModel& operator=(const RknnModel&) = delete;

    OutputShapes output_shapes() const;
    void run(cv::Mat& rgb) const;
    rknn_context context() const { return context_; }

private:
    rknn_context context_{};
};

class RknnOutputs {
public:
    RknnOutputs(const RknnModel& model, const OutputShapes& shapes);
    ~RknnOutputs();
    RknnOutputs(const RknnOutputs&) = delete;
    RknnOutputs& operator=(const RknnOutputs&) = delete;

    const float* data(std::size_t index) const;

private:
    rknn_context context_;
    std::vector<rknn_output> buffers_;
    std::vector<std::size_t> bytes_;
};

}  // namespace rknn_segmentation
