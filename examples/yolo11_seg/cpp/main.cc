#include "postprocess.h"
#include "rknn_api.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

namespace fs = std::filesystem;
using namespace yolo11_seg;

constexpr char kUsage[] =
    "Usage: rknn_yolo11_seg_demo --model MODEL.rknn --image IMAGE --output RESULT.png "
    "[--conf 0.25] [--iou 0.45]";

struct Options {
    fs::path model, image, output;
    float confidence = 0.25f;
    float iou = 0.45f;
};

float parse_threshold(const std::string& value, const std::string& option) {
    std::size_t end = 0;
    const double threshold = std::stod(value, &end);
    if (end != value.size() || !(threshold >= 0 && threshold <= 1)) {
        throw std::invalid_argument(option + " must be between 0 and 1");
    }
    return static_cast<float>(threshold);
}

Options parse_options(int argc, char* argv[]) {
    Options options;
    for (int i = 1; i < argc; i += 2) {
        const std::string option = argv[i];
        if (i + 1 == argc) {
            throw std::invalid_argument("Missing value for " + option);
        }
        const std::string value = argv[i + 1];
        if (option == "--model") {
            options.model = value;
        } else if (option == "--image") {
            options.image = value;
        } else if (option == "--output") {
            options.output = value;
        } else if (option == "--conf") {
            options.confidence = parse_threshold(value, option);
        } else if (option == "--iou") {
            options.iou = parse_threshold(value, option);
        } else {
            throw std::invalid_argument("Unknown option " + option);
        }
    }
    if (options.model.empty() || options.image.empty() || options.output.empty()) {
        throw std::invalid_argument("--model, --image and --output are required");
    }
    for (const auto& input : {options.model, options.image}) {
        if (!fs::is_regular_file(input)) {
            throw std::invalid_argument("File not found: " + input.string());
        }
        if (fs::exists(options.output) && fs::equivalent(options.output, input)) {
            throw std::invalid_argument("--output must differ from the input files");
        }
    }
    return options;
}

void check_rknn(int status, const char* operation) {
    if (status != RKNN_SUCC) {
        throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(status));
    }
}

class RknnContext {
public:
    explicit RknnContext(std::string model_path) {
        check_rknn(rknn_init(&value, model_path.data(), 0, 0, nullptr), "rknn_init");
    }
    ~RknnContext() { rknn_destroy(value); }
    RknnContext(const RknnContext&) = delete;
    RknnContext& operator=(const RknnContext&) = delete;

    rknn_context value{};
};

constexpr const char* kOutputError =
    "Expected the four-output YOLO11s-seg RK3588 model built by python/convert.py";

std::array<uint32_t, 4> check_model_outputs(rknn_context context) {
    const std::array<std::vector<uint32_t>, 4> expected_shapes{{
        {1, 4 * kDflBins, kCandidateCount},
        {1, kClassNames.size(), kCandidateCount},
        {1, kMaskChannels, kCandidateCount},
        {1, kMaskChannels, kMaskSize, kMaskSize},
    }};
    rknn_input_output_num count{};
    check_rknn(rknn_query(context, RKNN_QUERY_IN_OUT_NUM, &count, sizeof(count)), "query I/O count");
    if (count.n_input != 1 || count.n_output != expected_shapes.size()) {
        throw std::runtime_error(kOutputError);
    }

    std::array<uint32_t, 4> elements{};
    for (uint32_t index = 0; index < count.n_output; ++index) {
        rknn_tensor_attr attr{};
        attr.index = index;
        check_rknn(rknn_query(context, RKNN_QUERY_OUTPUT_ATTR, &attr, sizeof(attr)),
                   "query output shape");
        const auto& shape = expected_shapes[index];
        if (attr.n_dims != shape.size() || !std::equal(shape.begin(), shape.end(), attr.dims)) {
            throw std::runtime_error(std::string(kOutputError) +
                                     " (shape mismatch at output " + std::to_string(index) + ")");
        }
        elements[index] = attr.n_elems;
    }
    return elements;
}

class RknnOutputs {
public:
    explicit RknnOutputs(rknn_context context) : context_(context) {
        for (uint32_t i = 0; i < buffers_.size(); ++i) {
            buffers_[i].index = i;
            buffers_[i].want_float = 1;
        }
        check_rknn(rknn_outputs_get(context_, buffers_.size(), buffers_.data(), nullptr),
                   "rknn_outputs_get");
    }
    ~RknnOutputs() { rknn_outputs_release(context_, buffers_.size(), buffers_.data()); }
    RknnOutputs(const RknnOutputs&) = delete;
    RknnOutputs& operator=(const RknnOutputs&) = delete;

    const float* data(std::size_t index, uint32_t elements) const {
        const auto& buffer = buffers_.at(index);
        if (buffer.buf == nullptr || buffer.size != elements * sizeof(float)) {
            throw std::runtime_error("Unexpected float buffer size at output " + std::to_string(index));
        }
        return static_cast<const float*>(buffer.buf);
    }

private:
    rknn_context context_;
    std::array<rknn_output, 4> buffers_{};
};

void run_model(rknn_context context, cv::Mat& rgb) {
    rknn_input input{};
    input.type = RKNN_TENSOR_UINT8;
    input.fmt = RKNN_TENSOR_NHWC;
    input.buf = rgb.data;
    input.size = rgb.total() * rgb.elemSize();
    check_rknn(rknn_inputs_set(context, 1, &input), "rknn_inputs_set");
    check_rknn(rknn_run(context, nullptr), "rknn_run");
}

void draw_prediction(cv::Mat& image, const Prediction& prediction, const cv::Mat& mask,
                     int mask_pixels) {
    const std::array<cv::Scalar, kClassNames.size()> colors{{
        {30, 160, 240}, {235, 155, 30}, {45, 210, 80}, {210, 80, 220},
    }};
    const cv::Scalar& color = colors[prediction.class_id];
    cv::Mat tinted;
    cv::addWeighted(image, 0.60, cv::Mat(image.size(), image.type(), color), 0.40, 0, tinted);
    tinted.copyTo(image, mask);

    const auto& box = prediction.box;
    const cv::Point upper_left(std::floor(box[0]), std::floor(box[1]));
    const cv::Point lower_right(std::floor(box[2]), std::floor(box[3]));
    cv::rectangle(image, upper_left, lower_right, color, 2);
    std::ostringstream label;
    label << kClassNames[prediction.class_id] << ' ' << std::fixed << std::setprecision(2)
          << prediction.score;
    cv::putText(image, label.str(), cv::Point(upper_left.x, std::max(upper_left.y - 6, 20)),
                cv::FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv::LINE_AA);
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
        const Options options = parse_options(argc, argv);
        cv::Mat image = cv::imread(options.image.string());
        if (image.empty()) {
            throw std::runtime_error("Could not decode " + options.image.string());
        }
        cv::Rect content;
        cv::Mat rgb = prepare_input(image, content);

        const RknnContext context(options.model.string());
        check_rknn(rknn_set_core_mask(context.value, RKNN_NPU_CORE_AUTO), "rknn_set_core_mask");
        const auto elements = check_model_outputs(context.value);
        run_model(context.value, rgb);
        const RknnOutputs outputs(context.value);
        const auto predictions = decode_predictions(outputs.data(0, elements[0]),
                                                     outputs.data(1, elements[1]),
                                                     content, image.size(),
                                                     options.confidence, options.iou);
        const float* coefficients = outputs.data(2, elements[2]);
        const float* prototypes = outputs.data(3, elements[3]);

        std::size_t count = 0;
        for (const auto& prediction : predictions) {
            const cv::Mat mask = reconstruct_mask(prediction, coefficients, prototypes,
                                                  content, image.size());
            const int mask_pixels = mask.empty() ? 0 : cv::countNonZero(mask);
            if (mask_pixels > 0) {
                draw_prediction(image, prediction, mask, mask_pixels);
                ++count;
            }
        }

        if (options.output.has_parent_path()) {
            fs::create_directories(options.output.parent_path());
        }
        if (!cv::imwrite(options.output.string(), image)) {
            throw std::runtime_error("Could not write " + options.output.string());
        }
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
