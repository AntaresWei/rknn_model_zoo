#include "postprocess.h"

#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>

namespace yolo11_seg {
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

cv::Mat prepare_input(const cv::Mat& image, cv::Rect& content) {
    const double gain = static_cast<double>(kInputSize) / std::max(image.cols, image.rows);
    const int width = std::max(1, static_cast<int>(std::nearbyint(image.cols * gain)));
    const int height = std::max(1, static_cast<int>(std::nearbyint(image.rows * gain)));
    content = cv::Rect((kInputSize - width) / 2, (kInputSize - height) / 2, width, height);
    cv::Mat resized, padded, rgb;
    cv::resize(image, resized, content.size(), 0, 0, cv::INTER_LINEAR);
    cv::copyMakeBorder(resized, padded, content.y, kInputSize - content.br().y,
                       content.x, kInputSize - content.br().x, cv::BORDER_CONSTANT,
                       cv::Scalar(114, 114, 114));
    cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);
    return rgb;
}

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

    const float scale_x = static_cast<float>(image_size.width) / content.width;
    const float scale_y = static_cast<float>(image_size.height) / content.height;
    const float width = static_cast<float>(image_size.width);
    const float height = static_cast<float>(image_size.height);
    for (auto& prediction : kept) {
        auto& box = prediction.box;
        box[0] = std::clamp((box[0] - content.x) * scale_x, 0.0f, width);
        box[1] = std::clamp((box[1] - content.y) * scale_y, 0.0f, height);
        box[2] = std::clamp((box[2] - content.x) * scale_x, 0.0f, width);
        box[3] = std::clamp((box[3] - content.y) * scale_y, 0.0f, height);
    }
    return kept;
}

cv::Mat reconstruct_mask(const Prediction& prediction, const float* coefficients,
                         const float* prototypes, const cv::Rect& content, cv::Size image_size) {
    const auto& box = prediction.box;
    const cv::Point upper_left(std::ceil(box[0]), std::ceil(box[1]));
    const cv::Point lower_right(std::ceil(box[2]), std::ceil(box[3]));
    if (lower_right.x <= upper_left.x || lower_right.y <= upper_left.y) {
        return {};
    }

    cv::Mat logits = cv::Mat::zeros(kMaskSize, kMaskSize, CV_32F);
    float* result = logits.ptr<float>();
    constexpr int pixels = kMaskSize * kMaskSize;
    for (int channel = 0; channel < kMaskChannels; ++channel) {
        const float coefficient = coefficients[channel * kCandidateCount + prediction.candidate_index];
        const float* prototype = prototypes + channel * pixels;
        for (int pixel = 0; pixel < pixels; ++pixel) {
            result[pixel] += coefficient * prototype[pixel];
        }
    }

    cv::Mat padded_logits, original_logits;
    cv::resize(logits, padded_logits, cv::Size(kInputSize, kInputSize), 0, 0, cv::INTER_LINEAR);
    cv::resize(padded_logits(content), original_logits, image_size, 0, 0, cv::INTER_LINEAR);

    // Logit > 0 is equivalent to sigmoid(logit) > 0.5.
    const cv::Rect roi(upper_left, lower_right);
    cv::Mat mask = cv::Mat::zeros(image_size, CV_8U);
    cv::compare(original_logits(roi), 0, mask(roi), cv::CMP_GT);
    return mask;
}

}  // namespace yolo11_seg
