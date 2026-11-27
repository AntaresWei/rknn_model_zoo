#include "postprocess.h"

#include <opencv2/imgcodecs.hpp>

#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

using namespace rknn_segmentation;
using namespace yolo11_seg;

constexpr char kUsage[] =
    "Usage: rknn_yolo11_seg_demo --model MODEL.rknn --image IMAGE --output RESULT.png "
    "[--conf 0.25] [--iou 0.45]";

const OutputShapes kExpectedShapes{
    {1, 4 * kDflBins, kCandidateCount},
    {1, kClassNames.size(), kCandidateCount},
    {1, kMaskChannels, kCandidateCount},
    {1, kMaskChannels, kMaskSize, kMaskSize},
};

void draw_prediction(cv::Mat& image, const Prediction& prediction, const cv::Mat& mask,
                     int mask_pixels) {
    const std::array<cv::Scalar, kClassNames.size()> colors{{
        {30, 160, 240}, {235, 155, 30}, {45, 210, 80}, {210, 80, 220},
    }};
    const auto& box = prediction.box;
    const cv::Point upper_left(std::floor(box[0]), std::floor(box[1]));
    const cv::Point lower_right(std::floor(box[2]), std::floor(box[3]));
    std::ostringstream label;
    label << kClassNames[prediction.class_id] << ' ' << std::fixed << std::setprecision(2)
          << prediction.score;
    draw_instance(image, box, mask, colors[prediction.class_id], label.str());
    std::cout << label.str() << "  xyxy=(" << upper_left.x << ", " << upper_left.y << ", "
              << lower_right.x << ", " << lower_right.y << ")  mask_pixels=" << mask_pixels << '\n';
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc == 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
        std::cout << kUsage << '\n';
        return 0;
    }
    try {
        const Options options = parse_options(argc, argv, true);
        cv::Mat image = cv::imread(options.image.string());
        if (image.empty()) {
            throw std::runtime_error("Could not decode " + options.image.string());
        }
        cv::Rect content;
        cv::Mat rgb = prepare_input(image, content);

        const RknnModel model(options.model.string());
        const auto shapes = model.output_shapes();
        if (shapes != kExpectedShapes) {
            throw std::runtime_error("Expected the four-output YOLO11s-seg RK3588 model built by "
                                     "convert/convert_yolo11_seg.py");
        }
        model.run(rgb);
        const RknnOutputs outputs(model, shapes);
        const auto predictions = decode_predictions(outputs.data(0), outputs.data(1),
                                                     content, image.size(),
                                                     options.confidence, options.iou);
        const float* coefficients = outputs.data(2);
        const float* prototypes = outputs.data(3);

        std::size_t count = 0;
        for (const auto& prediction : predictions) {
            const cv::Mat mask = reconstruct_mask(prediction.box, coefficients + prediction.candidate_index,
                                                  kCandidateCount, prototypes, content, image.size());
            const int mask_pixels = mask.empty() ? 0 : cv::countNonZero(mask);
            if (mask_pixels > 0) {
                draw_prediction(image, prediction, mask, mask_pixels);
                ++count;
            }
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
