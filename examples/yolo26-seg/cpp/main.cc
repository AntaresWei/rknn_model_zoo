#include "coco_labels.h"
#include "rknn_segmentation.h"

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace {

using namespace rknn_segmentation;

constexpr char kUsage[] =
    "Usage: rknn_yolo26_seg_demo --model MODEL.rknn --image IMAGE --output RESULT.png "
    "[--conf 0.25]";
constexpr std::size_t kMaxDetections = 300;
constexpr int kPackedColumns = 6 + kMaskChannels;
constexpr int kClassCount = kCocoLabels.size();
const Shape kPrototypeShape{1, kMaskChannels, kMaskSize, kMaskSize};
const OutputShapes kPackedShapes{{1, kMaxDetections, kPackedColumns}, kPrototypeShape};
const OutputShapes kHeadShapes{{1, 4, kCandidateCount}, {1, kClassCount, kCandidateCount},
                               {1, kMaskChannels, kCandidateCount}, kPrototypeShape};

struct Prediction {
    cv::Vec4f box;  // xyxy in the padded input
    int class_id;
    float score;
    const float* coefficients;
    std::size_t coefficient_stride;
};

std::vector<Prediction> packed_predictions(const float* rows, float confidence) {
    std::vector<Prediction> predictions;
    for (std::size_t index = 0; index < kMaxDetections; ++index) {
        const float* row = rows + index * kPackedColumns;
        if (row[4] > confidence && row[5] >= 0 && row[5] < kClassCount &&
            row[5] == std::floor(row[5])) {
            predictions.push_back({{row[0], row[1], row[2], row[3]},
                                   static_cast<int>(row[5]), row[4], row + 6, 1});
        }
    }
    return predictions;
}

cv::Vec4f decode_box(const float* distances, int index) {
    int cell = index;
    for (int stride : kStrides) {
        const int grid = kInputSize / stride;
        if (cell < grid * grid) {
            const float x = cell % grid + 0.5f;
            const float y = cell / grid + 0.5f;
            return {(x - distances[index]) * stride,
                    (y - distances[kCandidateCount + index]) * stride,
                    (x + distances[2 * kCandidateCount + index]) * stride,
                    (y + distances[3 * kCandidateCount + index]) * stride};
        }
        cell -= grid * grid;
    }
    throw std::out_of_range("YOLO26 anchor index exceeds the feature grids");
}

std::vector<Prediction> head_predictions(const RknnOutputs& outputs, float confidence) {
    const float* distances = outputs.data(0);
    const float* scores = outputs.data(1);
    const float* coefficients = outputs.data(2);
    struct Anchor {
        int index;
        float best_score;
    };
    std::vector<Anchor> anchors;
    for (int index = 0; index < kCandidateCount; ++index) {
        float best_score = 0;
        for (int class_id = 0; class_id < kClassCount; ++class_id) {
            best_score = std::max(best_score, scores[class_id * kCandidateCount + index]);
        }
        if (best_score > confidence) {
            anchors.push_back({index, best_score});
        }
    }
    // Match the one-to-one head: rank anchors, then rank anchor/class pairs.
    std::stable_sort(anchors.begin(), anchors.end(), [](const Anchor& a, const Anchor& b) {
        return a.best_score > b.best_score;
    });
    anchors.resize(std::min(anchors.size(), kMaxDetections));

    struct Candidate {
        int index;
        int class_id;
        float score;
    };
    std::vector<Candidate> candidates;
    for (const auto& anchor : anchors) {
        for (int class_id = 0; class_id < kClassCount; ++class_id) {
            const float score = scores[class_id * kCandidateCount + anchor.index];
            if (score > confidence) {
                candidates.push_back({anchor.index, class_id, score});
            }
        }
    }
    std::stable_sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        return a.score > b.score;
    });
    candidates.resize(std::min(candidates.size(), kMaxDetections));

    std::vector<Prediction> predictions;
    for (const auto& candidate : candidates) {
        predictions.push_back({decode_box(distances, candidate.index),
                               candidate.class_id, candidate.score,
                               coefficients + candidate.index, kCandidateCount});
    }
    return predictions;
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc == 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
        std::cout << kUsage << '\n';
        return 0;
    }
    try {
        const auto options = parse_options(argc, argv, false);
        cv::Mat image = cv::imread(options.image.string());
        if (image.empty()) {
            throw std::runtime_error("Could not decode " + options.image.string());
        }
        cv::Rect content;
        cv::Mat rgb = prepare_input(image, content);
        const RknnModel model(options.model.string());
        const auto shapes = model.output_shapes();
        const bool packed = shapes == kPackedShapes;
        if (!packed && shapes != kHeadShapes) {
            throw std::runtime_error("Expected YOLO26n-seg packed FP16 outputs or four INT8 "
                                     "outputs for CPU decoding");
        }

        model.run(rgb);
        const RknnOutputs outputs(model, shapes);
        const auto predictions = packed ? packed_predictions(outputs.data(0), options.confidence)
                                        : head_predictions(outputs, options.confidence);
        const float* prototypes = outputs.data(shapes.size() - 1);
        std::size_t count = 0;
        for (const auto& prediction : predictions) {
            if (!std::all_of(prediction.box.val, prediction.box.val + 4,
                             [](float coordinate) { return std::isfinite(coordinate); })) {
                continue;
            }
            const auto box = scale_box(prediction.box, content, image.size());
            const auto mask = reconstruct_mask(box, prediction.coefficients, prediction.coefficient_stride,
                                               prototypes, content, image.size());
            const int mask_pixels = mask.empty() ? 0 : cv::countNonZero(mask);
            if (mask_pixels == 0) {
                continue;
            }
            const char* name = kCocoLabels[prediction.class_id];
            std::ostringstream label;
            label << name << ' ' << std::fixed << std::setprecision(2) << prediction.score;
            draw_instance(image, box, mask, cv::Scalar(45, 210, 80), label.str());
            std::cout << name << " class_id=" << prediction.class_id << " score="
                      << std::fixed << std::setprecision(6) << prediction.score
                      << " xyxy=" << std::setprecision(2) << box << " mask_pixels=" << mask_pixels << '\n';
            ++count;
        }
        save_image(options.output, image);
        std::cout << "Saved " << options.output.string() << " (" << count << " instances)\n";
        return 0;
    } catch (const std::invalid_argument& error) {
        std::cerr << error.what() << '\n' << kUsage << '\n';
        return 2;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
