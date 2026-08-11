#include "input_preprocessing.h"

#include <cstddef>
#include <cmath>
#include <stdexcept>

#include <opencv2/core/utility.hpp>
#include <opencv2/imgproc.hpp>

namespace yolo_nexus {
namespace {

void ValidateInput(const cv::Mat& bgr) {
    const int channel_count = bgr.channels();
    if (bgr.empty() || (channel_count != 3 && channel_count != 4)) {
        throw std::runtime_error(
            "Inference input must have three or four channels.");
    }
}

void FillRgbBlob(const cv::Mat& image, cv::Mat& blob) {
    const int width = image.cols;
    const int height = image.rows;
    const int channel_count = image.channels();
    const int blob_sizes[] = {1, 3, height, width};
    blob.create(4, blob_sizes, CV_32F);

    float* const blob_data = reinterpret_cast<float*>(blob.data);
    const std::size_t plane_size =
        static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    float* const red = blob_data;
    float* const green = blob_data + plane_size;
    float* const blue = blob_data + plane_size * 2;
    constexpr float kScale = 1.0f / 255.0f;

    cv::parallel_for_(cv::Range(0, height), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            const unsigned char* pixel = image.ptr<unsigned char>(y);
            std::size_t output_index =
                static_cast<std::size_t>(y) * static_cast<std::size_t>(width);
            for (int x = 0; x < width; ++x, ++output_index) {
                blue[output_index] = static_cast<float>(pixel[0]) * kScale;
                green[output_index] = static_cast<float>(pixel[1]) * kScale;
                red[output_index] = static_cast<float>(pixel[2]) * kScale;
                pixel += channel_count;
            }
        }
    });
}

}

void PrepareYoloInput(
    const cv::Mat& bgr,
    int input_width,
    int input_height,
    cv::Mat& resized,
    cv::Mat& blob) {
    ValidateInput(bgr);

    cv::resize(bgr, resized, {input_width, input_height}, 0.0, 0.0, cv::INTER_LINEAR);
    FillRgbBlob(resized, blob);
}

void PrepareClassificationInput(
    const cv::Mat& bgr,
    int input_width,
    int input_height,
    cv::Mat& resized,
    cv::Mat& blob) {
    ValidateInput(bgr);

    const double scale = (std::max)(
        static_cast<double>(input_width) / static_cast<double>(bgr.cols),
        static_cast<double>(input_height) / static_cast<double>(bgr.rows));
    const int resized_width = (std::max)(
        input_width,
        static_cast<int>(std::round(bgr.cols * scale)));
    const int resized_height = (std::max)(
        input_height,
        static_cast<int>(std::round(bgr.rows * scale)));

    cv::Mat scaled;
    cv::resize(
        bgr,
        scaled,
        {resized_width, resized_height},
        0.0,
        0.0,
        cv::INTER_LINEAR);
    const int left = (resized_width - input_width) / 2;
    const int top = (resized_height - input_height) / 2;
    resized = scaled({left, top, input_width, input_height}).clone();
    FillRgbBlob(resized, blob);
}

}
