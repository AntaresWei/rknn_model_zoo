#include "rknn_segmentation.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <stdexcept>

namespace rknn_segmentation {
namespace {

float parse_threshold(const std::string& value, const std::string& option) {
    std::size_t end = 0;
    const double threshold = std::stod(value, &end);
    if (end != value.size() || !(threshold >= 0 && threshold <= 1)) {
        throw std::invalid_argument(option + " must be between 0 and 1");
    }
    return static_cast<float>(threshold);
}

void check_rknn(int status, const char* operation) {
    if (status != RKNN_SUCC) {
        throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(status));
    }
}

}  // namespace

Options parse_options(int argc, char* argv[], bool use_nms) {
    namespace fs = std::filesystem;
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
        } else if (option == "--iou" && use_nms) {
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

void save_image(const std::filesystem::path& path, const cv::Mat& image) {
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
    if (!cv::imwrite(path.string(), image)) {
        throw std::runtime_error("Could not write " + path.string());
    }
}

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

cv::Vec4f scale_box(cv::Vec4f box, const cv::Rect& content, cv::Size image_size) {
    const float width = static_cast<float>(image_size.width);
    const float height = static_cast<float>(image_size.height);
    const float scale_x = width / content.width;
    const float scale_y = height / content.height;
    box[0] = std::clamp((box[0] - content.x) * scale_x, 0.0f, width);
    box[1] = std::clamp((box[1] - content.y) * scale_y, 0.0f, height);
    box[2] = std::clamp((box[2] - content.x) * scale_x, 0.0f, width);
    box[3] = std::clamp((box[3] - content.y) * scale_y, 0.0f, height);
    return box;
}

cv::Mat reconstruct_mask(const cv::Vec4f& box, const float* coefficients,
                         std::size_t coefficient_stride, const float* prototypes,
                         const cv::Rect& content, cv::Size image_size) {
    const cv::Point upper_left(std::ceil(box[0]), std::ceil(box[1]));
    const cv::Point lower_right(std::ceil(box[2]), std::ceil(box[3]));
    if (lower_right.x <= upper_left.x || lower_right.y <= upper_left.y) {
        return {};
    }

    cv::Mat logits = cv::Mat::zeros(kMaskSize, kMaskSize, CV_32F);
    float* result = logits.ptr<float>();
    constexpr int pixels = kMaskSize * kMaskSize;
    for (int channel = 0; channel < kMaskChannels; ++channel) {
        const float coefficient = coefficients[channel * coefficient_stride];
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

void draw_instance(cv::Mat& image, const cv::Vec4f& box, const cv::Mat& mask,
                   const cv::Scalar& color, const std::string& label) {
    cv::Mat tinted;
    cv::addWeighted(image, 0.60, cv::Mat(image.size(), image.type(), color), 0.40, 0, tinted);
    tinted.copyTo(image, mask);
    const cv::Point upper_left(std::floor(box[0]), std::floor(box[1]));
    const cv::Point lower_right(std::floor(box[2]), std::floor(box[3]));
    cv::rectangle(image, upper_left, lower_right, color, 2);
    cv::putText(image, label, cv::Point(upper_left.x, std::max(upper_left.y - 6, 20)),
                cv::FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv::LINE_AA);
}

RknnModel::RknnModel(std::string path) {
    check_rknn(rknn_init(&context_, path.data(), 0, 0, nullptr), "rknn_init");
    const int status = rknn_set_core_mask(context_, RKNN_NPU_CORE_AUTO);
    if (status != RKNN_SUCC) {
        rknn_destroy(context_);
        check_rknn(status, "rknn_set_core_mask");
    }
}

RknnModel::~RknnModel() {
    rknn_destroy(context_);
}

OutputShapes RknnModel::output_shapes() const {
    rknn_input_output_num count{};
    check_rknn(rknn_query(context_, RKNN_QUERY_IN_OUT_NUM, &count, sizeof(count)), "query I/O count");
    if (count.n_input != 1) {
        throw std::runtime_error("Expected one RKNN image input");
    }
    OutputShapes shapes;
    for (uint32_t index = 0; index < count.n_output; ++index) {
        rknn_tensor_attr attr{};
        attr.index = index;
        check_rknn(rknn_query(context_, RKNN_QUERY_OUTPUT_ATTR, &attr, sizeof(attr)),
                   "query output shape");
        shapes.emplace_back(attr.dims, attr.dims + attr.n_dims);
    }
    return shapes;
}

void RknnModel::run(cv::Mat& rgb) const {
    rknn_input input{};
    input.type = RKNN_TENSOR_UINT8;
    input.fmt = RKNN_TENSOR_NHWC;
    input.buf = rgb.data;
    input.size = rgb.total() * rgb.elemSize();
    check_rknn(rknn_inputs_set(context_, 1, &input), "rknn_inputs_set");
    check_rknn(rknn_run(context_, nullptr), "rknn_run");
}

RknnOutputs::RknnOutputs(const RknnModel& model, const OutputShapes& shapes)
    : context_(model.context()), buffers_(shapes.size()) {
    for (std::size_t index = 0; index < shapes.size(); ++index) {
        buffers_[index].index = index;
        buffers_[index].want_float = 1;
        bytes_.push_back(std::accumulate(shapes[index].begin(), shapes[index].end(),
                                         sizeof(float), std::multiplies<>()));
    }
    check_rknn(rknn_outputs_get(context_, buffers_.size(), buffers_.data(), nullptr),
               "rknn_outputs_get");
}

RknnOutputs::~RknnOutputs() {
    rknn_outputs_release(context_, buffers_.size(), buffers_.data());
}

const float* RknnOutputs::data(std::size_t index) const {
    const auto& buffer = buffers_.at(index);
    if (buffer.buf == nullptr || buffer.size != bytes_[index]) {
        throw std::runtime_error("Unexpected float buffer size at output " + std::to_string(index));
    }
    return static_cast<const float*>(buffer.buf);
}

}  // namespace rknn_segmentation
