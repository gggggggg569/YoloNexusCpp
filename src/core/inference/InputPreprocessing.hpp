// ============================================================================
//  InputPreprocessing.hpp
//  Подготовка входа.
// ============================================================================

#pragma once

#include "core/Types.hpp"

#include <opencv2/core/mat.hpp>

namespace yolo_nexus
{

void PrepareYoloInput(
    const cv::Mat& bgr,
    int            input_width,
    int            input_height,
    cv::Mat&       resized,
    cv::Mat&       blob,
    bool           packed_rgb = false
);

// Прямоугольник изображения внутри тензора без полей.
cv::Rect PrepareLetterboxInput(
    const cv::Mat& bgr,
    int            input_width,
    int            input_height,
    cv::Mat&       resized,
    cv::Mat&       blob,
    bool           packed_rgb = false
);

void UndoDetectionLetterbox(
    const cv::Rect&         content,
    cv::Size                input_size,
    std::vector<Detection>& detections
);

void PrepareClassificationInput(
    const cv::Mat& bgr,
    int            input_width,
    int            input_height,
    cv::Mat&       resized,
    cv::Mat&       blob,
    bool           packed_rgb = false
);

}
