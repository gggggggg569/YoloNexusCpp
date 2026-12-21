// ============================================================================
//  Overlay.hpp
//  Наложение результатов.
// ============================================================================

#pragma once

#include "core/Types.hpp"

#include <opencv2/core/mat.hpp>

#include <vector>

namespace yolo_nexus
{

void DrawOverlay(
    cv::Mat&                           frame,
    const VisionResult&                result,
    int                                input_width,
    int                                input_height,
    const std::vector<DetectionClass>& detection_classes,
    float                              mask_alpha
);

}
