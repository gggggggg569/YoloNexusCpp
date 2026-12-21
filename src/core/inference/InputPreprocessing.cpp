// ============================================================================
//  InputPreprocessing.cpp
//  Подготовка входа.
// ============================================================================

#include "core/inference/InputPreprocessing.hpp"

#include <opencv2/core/hal/intrin.hpp>
#include <opencv2/core/utility.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace yolo_nexus
{
namespace
{

void ValidateInput(const cv::Mat& image, int width, int height)
{
    if (image.empty() || image.dims != 2 || (image.type() != CV_8UC3 && image.type() != CV_8UC4))
    {
        throw std::invalid_argument("Inference input must be an 8-bit BGR or BGRA image.");
    }
    if (width <= 0 || height <= 0)
    {
        throw std::invalid_argument("Model input dimensions must be positive.");
    }
}


constexpr float kScale = 1.0f / 255.0f;

#if CV_SIMD128
void StoreNormalized(cv::v_uint8x16 bytes, float* destination)
{
    cv::v_uint16x8 lo, hi;
    cv::v_expand(bytes, lo, hi);
    const auto scale      = cv::v_setall_f32(kScale);
    auto       store_four = [&](int offset, cv::v_uint32x4 values)
    {
        cv::v_store(
            destination + offset,
            cv::v_mul(cv::v_cvt_f32(cv::v_reinterpret_as_s32(values)), scale)
        );
    };
    store_four(0, cv::v_expand_low(lo));
    store_four(4, cv::v_expand_high(lo));
    store_four(8, cv::v_expand_low(hi));
    store_four(12, cv::v_expand_high(hi));
}
#endif

template <int Channels>
void FillRgbPlanes(const cv::Mat& image, int stride, float* red, float* green, float* blue)
{
    cv::parallel_for_(
        cv::Range(0, image.rows),
        [&](const cv::Range& rows)
        {
            for (int y = rows.start; y < rows.end; ++y)
            {
                const auto* pixel  = image.ptr<unsigned char>(y);
                const auto  offset = static_cast<std::size_t>(y) * stride;
                int         x      = 0;
#if CV_SIMD128
                for (; x <= image.cols - 16; x += 16, pixel += 16 * Channels)
                {
                    cv::v_uint8x16 b, g, r;
                    if constexpr (Channels == 4)
                    {
                        cv::v_uint8x16 alpha;
                        cv::v_load_deinterleave(pixel, b, g, r, alpha);
                    }
                    else
                    {
                        cv::v_load_deinterleave(pixel, b, g, r);
                    }
                    StoreNormalized(r, red + offset + x);
                    StoreNormalized(g, green + offset + x);
                    StoreNormalized(b, blue + offset + x);
                }
#endif
                for (; x < image.cols; ++x, pixel += Channels)
                {
                    red[offset + x]   = pixel[2] * kScale;
                    green[offset + x] = pixel[1] * kScale;
                    blue[offset + x]  = pixel[0] * kScale;
                }
            }
        }
    );
}


void FillRgbBlob(
    const cv::Mat& image,
    cv::Mat&       blob,
    cv::Size       size,
    bool           packed_rgb,
    cv::Point      origin = {}
)
{
    if (packed_rgb)
    {
        blob.create(size, CV_8UC3);
        if (image.size() != size)
        {
            blob.setTo(cv::Scalar::all(114));
        }
        cv::Mat target = blob(cv::Rect(origin, image.size()));
        cv::cvtColor(image, target, image.channels() == 4 ? cv::COLOR_BGRA2RGB : cv::COLOR_BGR2RGB);
        return;
    }
    const int sizes[] = {1, 3, size.height, size.width};
    blob.create(4, sizes, CV_32F);
    const auto plane_size = static_cast<std::size_t>(size.width) * size.height;
    const auto start      = static_cast<std::size_t>(origin.y) * size.width + origin.x;
    float*     red        = blob.ptr<float>() + start;
    float*     green      = red + plane_size;
    float*     blue       = green + plane_size;
    if (image.size() != size)
    {
        constexpr float pad = 114.0f * kScale;
        for (int channel = 0; channel < 3; ++channel)
        {
            float* plane = blob.ptr<float>() + plane_size * channel;
            std::fill_n(plane, static_cast<std::size_t>(origin.y) * size.width, pad);
            const int bottom = origin.y + image.rows;
            std::fill(
                plane + static_cast<std::size_t>(bottom) * size.width,
                plane + plane_size,
                pad
            );
            if (image.cols != size.width)
            {
                for (int row = origin.y; row < bottom; ++row)
                {
                    float* line = plane + static_cast<std::size_t>(row) * size.width;
                    std::fill_n(line, origin.x, pad);
                    std::fill(line + origin.x + image.cols, line + size.width, pad);
                }
            }
        }
    }
    if (image.channels() == 4)
    {
        FillRgbPlanes<4>(image, size.width, red, green, blue);
    }
    else
    {
        FillRgbPlanes<3>(image, size.width, red, green, blue);
    }
}


const cv::Mat& ResizeIfNeeded(const cv::Mat& source, cv::Size size, cv::Mat& scratch)
{
    if (source.size() == size)
    {
        return source;
    }
    cv::resize(source, scratch, size, 0.0, 0.0, cv::INTER_LINEAR);
    return scratch;
}

}


void PrepareYoloInput(
    const cv::Mat& bgr,
    int            input_width,
    int            input_height,
    cv::Mat&       resized,
    cv::Mat&       blob,
    bool           packed_rgb
)
{
    ValidateInput(bgr, input_width, input_height);
    const cv::Size size(input_width, input_height);
    FillRgbBlob(ResizeIfNeeded(bgr, size, resized), blob, size, packed_rgb);
}


cv::Rect PrepareLetterboxInput(
    const cv::Mat& bgr,
    int            input_width,
    int            input_height,
    cv::Mat&       resized,
    cv::Mat&       blob,
    bool           packed_rgb
)
{
    ValidateInput(bgr, input_width, input_height);
    const double   scale  = (std::min)(static_cast<double>(input_width) / bgr.cols,
                                       static_cast<double>(input_height) / bgr.rows);
    const int      width  = std::clamp(cvRound(bgr.cols * scale), 1, input_width);
    const int      height = std::clamp(cvRound(bgr.rows * scale), 1, input_height);
    const cv::Rect content((input_width - width) / 2, (input_height - height) / 2, width, height);
    FillRgbBlob(
        ResizeIfNeeded(bgr, content.size(), resized),
        blob,
        {input_width, input_height},
        packed_rgb,
        content.tl()
    );
    return content;
}


void UndoDetectionLetterbox(
    const cv::Rect&         content,
    cv::Size                size,
    std::vector<Detection>& detections
)
{
    // Трекер и вывод работают в координатах растянутого входа модели.
    const float sx      = static_cast<float>(size.width) / content.width;
    const float sy      = static_cast<float>(size.height) / content.height;
    auto        restore = [](float coordinate, int offset, float gain, int limit)
    {
        return std::clamp((coordinate - offset) * gain, 0.0f, static_cast<float>(limit));
    };
    for (auto& box : detections)
    {
        box.x1 = restore(box.x1, content.x, sx, size.width);
        box.y1 = restore(box.y1, content.y, sy, size.height);
        box.x2 = restore(box.x2, content.x, sx, size.width);
        box.y2 = restore(box.y2, content.y, sy, size.height);
    }
    std::erase_if(
        detections,
        [](const Detection& box)
        {
            return !(box.x1 < box.x2 && box.y1 < box.y2);
        }
    );
}


void PrepareClassificationInput(
    const cv::Mat& bgr,
    int            input_width,
    int            input_height,
    cv::Mat&       resized,
    cv::Mat&       blob,
    bool           packed_rgb
)
{
    ValidateInput(bgr, input_width, input_height);

    const double scale  = (std::max)(static_cast<double>(input_width) / bgr.cols,
                                     static_cast<double>(input_height) / bgr.rows);
    const int    width  = (std::max)(input_width, static_cast<int>(std::round(bgr.cols * scale)));
    const int    height = (std::max)(input_height, static_cast<int>(std::round(bgr.rows * scale)));
    const cv::Mat& scaled = ResizeIfNeeded(bgr, {width, height}, resized);
    const cv::Rect
        crop((width - input_width) / 2, (height - input_height) / 2, input_width, input_height);
    FillRgbBlob(scaled(crop), blob, crop.size(), packed_rgb);
}

}
