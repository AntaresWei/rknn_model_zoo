#include "postprocess.h"

#include <opencv2/dnn.hpp>

#include <algorithm>
#include <cmath>

namespace yolo11_seg {
using namespace rknn_segmentation;
namespace {

float decode_distance(const float* regression, int index, int edge) {
    std::array<float, kDflBins> logits{};
    for (int bin = 0; bin < kDflBins; ++bin) {
        logits[bin] = regression[(edge * kDflBins + bin) * kCandidateCount + index];
    }
    const float peak = *std::max_element(logits.begin(), logits.end());
    float total = 0;
    float weighted = 0;
    // Expected bin index under the softmax distribution.
    for (int bin = 0; bin < kDflBins; ++bin) {
        const float weight = std::exp(logits[bin] - peak);
        total += weight;
        weighted += weight * bin;
    }
    return weighted / total;
}

}  // namespace

std::vector<Prediction> decode_predictions(const float* regression, const float* scores,
                                           const cv::Rect& content, cv::Size image_size,
                                           float confidence, float iou) {
    std::array<std::vector<Prediction>, kClassNames.size()> by_class;
    int offset = 0;
    for (int stride : kStrides) {
        const int grid = kInputSize / stride;
        for (int cell = 0; cell < grid * grid; ++cell) {
            const int index = offset + cell;
            int class_id = 0;
            float score = scores[index];
            for (int cls = 1; cls < static_cast<int>(kClassNames.size()); ++cls) {
                const float value = scores[cls * kCandidateCount + index];
                if (value > score) {
                    score = value;
                    class_id = cls;
                }
            }
            if (score <= confidence) {
                continue;
            }

            const float x = cell % grid + 0.5f;
            const float y = cell / grid + 0.5f;
            const cv::Vec4f box{
                (x - decode_distance(regression, index, 0)) * stride,
                (y - decode_distance(regression, index, 1)) * stride,
                (x + decode_distance(regression, index, 2)) * stride,
                (y + decode_distance(regression, index, 3)) * stride,
            };
            by_class[class_id].push_back({box, class_id, index, score});
        }
        offset += grid * grid;
    }

    std::vector<Prediction> kept;
    for (const auto& candidates : by_class) {
        std::vector<cv::Rect2d> boxes;
        std::vector<float> confidences;
        for (const auto& prediction : candidates) {
            const auto& box = prediction.box;
            boxes.emplace_back(box[0], box[1], box[2] - box[0], box[3] - box[1]);
            confidences.push_back(prediction.score);
        }
        std::vector<int> indices;
        cv::dnn::NMSBoxes(boxes, confidences, confidence, iou, indices);
        for (int index : indices) {
            kept.push_back(candidates[index]);
        }
    }
    std::stable_sort(kept.begin(), kept.end(), [](const auto& lhs, const auto& rhs) {
        return lhs.score > rhs.score;
    });
    constexpr std::size_t max_detections = 300;
    kept.resize(std::min(kept.size(), max_detections));

    for (auto& prediction : kept) {
        prediction.box = scale_box(prediction.box, content, image_size);
    }
    return kept;
}

}  // namespace yolo11_seg
